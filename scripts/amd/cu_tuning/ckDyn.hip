// Persistent p3. Call ck_setup on the selected device before graph
// capture. Calls and graph replays share a queue and must be serialized.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
#define D __device__ __forceinline__
constexpr int maxRows=152064;
struct Workspace {
    alignas(128) unsigned ticket;
    alignas(128) unsigned arrived[maxRows/8];
    f4 parts[(4<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int limit=65536;

struct Layout {
    // First cut row blocks contain full tiles each. Subsequent blocks
    // contain up to tail tiles. Each tile covers eight output rows.
    int pitch,m,splits,shift,full,tail,cut,jobs;
};
struct Job {
    int row,n,slice,start,end;
    D Job(const Layout& p,int ticket) {
        slice=ticket&(p.splits-1);
        int block=ticket>>p.shift;
        int first=block<p.cut ? block*p.full : p.cut*p.full+(block-p.cut)*p.tail;
        row=first*8;
        n=min(block<p.cut ? p.full : p.tail,(p.m+7)/8-first);
        int stripes=p.pitch/64;
        start=((stripes*slice)>>p.shift)*64;
        end=((stripes*(slice+1))>>p.shift)*64;
    }
};

// The first empty ticket retires its group. Exactly jobs+gridDim.x
// increments occur, even if some groups arrive after all useful claims.
struct Queue {
    Workspace* ws;
    unsigned last;
    bool leader;
    unsigned pending=0;
    D void request() {
        if (leader) pending=atomicInc(&ws->ticket,last);
        __builtin_amdgcn_sched_barrier(0);
    }
    D int broadcast(unsigned* slot) const {
        if (leader) *slot=pending;
        __syncthreads();
        return __builtin_amdgcn_readfirstlane(*slot);
    }
};

D f4 dot(f4 x,f4 w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x,w,s,0,0,0);
#else
    using b4=__bf16 __attribute__((vector_size(8)));
    union Pack { f4 v; b4 h[2]; };
    Pack a{x}, b{w};
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[0],b.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[1],b.h[1],s,0,0,0);
#endif
}
D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

// Two U=4 windows per eight rows. The scalar identity prevents hoisting
// a base pointer for every row across the K loop.
template<int R> struct Stripe {
    f4 w[R];
    template<bool Publish,bool NT=true>
    D void issue(const f4* a,int pitch,int lane,f4* tmp,Queue& q,bool ask=false) {
        asm volatile("" : "+s"(pitch));
#pragma unroll
        for (int i=0;i<R;i+=4) {
            f4 incoming[4];
#pragma unroll
            for (int j=0;j<4;++j) {
                const f4* p=a+(i+j)*pitch+lane;
                if constexpr (NT) incoming[j]=__builtin_nontemporal_load(p);
                else incoming[j]=*p;
            }
            __builtin_amdgcn_sched_barrier(0);
            if (i==R-4 && ask) q.request();
            if constexpr (Publish) {
#pragma unroll
                for (int j=0;j<4;++j) tmp[(i+j)*64+(lane^(i+j))]=w[i+j];
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j=0;j<4;++j) w[i+j]=incoming[j];
        }
        if constexpr (Publish) exchange();
    }
    D void drain(int lane,f4* tmp) const {
#pragma unroll
        for (int i=0;i<R;++i) tmp[i*64+(lane^i)]=w[i];
        exchange();
    }
};

D int packet(int lane,int j) { return 4*j+(lane>>4)+4*(lane&8); }
D f4 fold(f4 v) {
#pragma unroll
    for (int i=0;i<4;++i) v[i]+=__shfl_xor(v[i],40,64);
    return v;
}
struct Input {
    f4 z[8];
    D void read(const f4* tmp,int lane) {
#pragma unroll
        for (int j=0;j<8;++j) z[j]=tmp[64*(lane&7)+(packet(lane,j)^(lane&7))];
        exchange();
    }
    D f4 apply(const f4* tmp,int lane,f4 acc) const {
#pragma unroll
        for (int i=0;i<8;++i)
            acc=dot(z[i],tmp[64*(lane&7)+(packet(lane,i)^(lane&7))],acc);
        exchange();
        return acc;
    }
};

D void write4(f4 v,int i,int row,const bf* bias,bf* y,int m) {
    int r=min(row,m-8)+(i&7);
    if (r<row) return;
    float b=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
    for (int j=0;j<4;++j) y[(4*(i>>3)+j)*m+r]=__float2bfloat16(v[j]+b);
}

// One producer wave per tile per slice. UC storage follows ckTeam2.
// The ticket and the arrival for this tile are independent counters.
template<bool Split>
D void commit(f4 v,int lane,int row,int slice,const Layout& p,
              Workspace* ws,const bf* bias,bf* y) {
    if constexpr (!Split) {
        if (lane<16) write4(v,lane,row,bias,y,p.m);
    } else {
        f4* parts=ws->parts+row*2*p.splits;
        if (lane<16) parts[slice*16+lane]=v;
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/8,unsigned(p.splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(p.splits-1)) return;
        asm volatile("" ::: "memory");
        if (lane<16) {
            f4 a=parts[lane],b=parts[16+lane];
            f4 s=a+b;
            if (p.splits==4) {
                f4 c=parts[32+lane],d=parts[48+lane];
                s+=c; s+=d;
            }
            write4(s,lane,row,bias,y,p.m);
        }
    }
}

D f4 reduce(const f4* p,int waves) {
    f4 a=p[0], b=p[512], c=p[1024], d=p[1536];
    f4 v=(a+b)+(c+d);
    if (waves>=8) {
        f4 e=p[2048],f=p[2560],g=p[3072],h=p[3584];
        v+=(e+f)+(g+h);
        if (waves==10) v+=p[4096]+p[4608];
    } else {
#pragma unroll
        for (int j=4;j<7;++j) if (j<waves) v+=p[j*512];
    }
    return v;
}

// Cache=1 or 2: exactly that many 512-column stripes per wave across
// the whole K. Cache=0 streams arbitrary stripe counts and supports slices.
template<int Cache,bool Split,int T>
__global__ __launch_bounds__(Cache==1 ? 640 : 512)
void local(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
           bf* y,Workspace* ws,Layout p) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int step=waves*64;
    f4* tmp=buf+512*wave;
    // The last packet of wave zero's buffer is free after its exchange.
    // The second group barrier protects readers before reuse.
    unsigned* slot=reinterpret_cast<unsigned*>(buf+511);
    Queue q{ws,unsigned(p.jobs+gridDim.x-1),threadIdx.x==0};
    q.request();
    int id=q.broadcast(slot);
    if (id>=p.jobs) return;
    __syncthreads();

    Input cache[Cache ? Cache : 1];
#pragma unroll
    for (int i=0;i<Cache;++i) {
        Stripe<8> raw;
        raw.issue<false,false>(x+wave*64+i*step,p.pitch,lane,tmp,q);
        raw.drain(lane,tmp);
        cache[i].read(tmp,lane);
    }

    Stripe<8> first;
    Job job(p,id);
    auto preload=[&](const Job& j) __attribute__((always_inline)) {
        int k=j.start+wave*64;
        first.issue<false>(w+size_t(min(j.row,p.m-8))*p.pitch+k,p.pitch,
                           lane,tmp,q,j.n==1 && k+step>=j.end);
    };
    preload(job);
#pragma clang loop unroll(disable)
    while (true) {
        f4 sums[T]={};
        auto compute=[&](int pass) __attribute__((always_inline)) {
            int k=job.start+wave*64+pass*step;
            Stripe<8> raw;
            if constexpr (!Cache)
                raw.issue<false,false>(x+k,p.pitch,lane,tmp,q);
            if (pass) {
                first.issue<false>(w+size_t(min(job.row,p.m-8))*p.pitch+k,
                                   p.pitch,lane,tmp,q,job.n==1 && k+step>=job.end);
            }
            Input z;
            if constexpr (!Cache) {
                raw.drain(lane,tmp);
                z.read(tmp,lane);
            } else if constexpr (Cache==1) z=cache[0];
            else z=pass ? cache[1] : cache[0];
#pragma unroll
            for (int i=0;i<T;++i) {
                // Larger blocks are full or shrunk to one/two tiles.
                if (i<2 ? i>=job.n : job.n!=T) continue;
                if (i==T-1 || (i<2 && i+1==job.n)) {
                    first.drain(lane,tmp);
                } else {
                    const f4* b=w+size_t(min(job.row+8*(i+1),p.m-8))*p.pitch+k;
                    bool lastK=Cache ? pass==Cache-1 : k+step>=job.end;
                    first.issue<true>(b,p.pitch,lane,tmp,q,
                        (i==0 || i==T-2) && i+2==job.n && lastK);
                }
                sums[i]=z.apply(tmp,lane,sums[i]);
            }
        };
        if constexpr (Cache) {
#pragma unroll
            for (int i=0;i<Cache;++i) compute(i);
        } else {
#pragma clang loop unroll(disable)
            for (int i=0;job.start+wave*64+i*step<job.end;++i) compute(i);
        }
        int index=(lane>>4)*8+(lane&7);
#pragma unroll
        for (int i=0;i<T;++i) {
            if (i<2 ? i<job.n : job.n==T) {
                f4 v=fold(sums[i]);
                if (lane<32 && !(lane&8)) tmp[i*16+index]=v;
            }
        }
        // Piggyback ticket publication on the partials barrier. Issue
        // the successor's first two windows before reducing this block.
        int next=q.broadcast(slot);
        Job done=job;
        if (next<p.jobs) {
            job=Job(p,next);
            preload(job);
        }
        for (int i=wave;i<done.n;i+=waves) {
            f4 v={};
            if (lane<16) v=reduce(buf+16*i+lane,waves);
            commit<Split>(v,lane,done.row+8*i,done.slice,p,ws,bias,y);
        }
        if (next>=p.jobs) break;
        __syncthreads();
    }
}

// One row tile per wave for resident X and 16-request panels. For wide K
// at B32/64 all waves can instead contribute to the same 16 output rows.
template<int B,int SharedWaves>
__global__ __launch_bounds__(B==8 ? 512 : 256)
void team(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
          bf* y,Workspace* ws,int m,int pitch,int jobs) {
    extern __shared__ f4 buf[];
    constexpr bool small=B==8, shared=SharedWaves!=0;
    constexpr int R=small?8:16, N=small?1:B/16;
    int lane=threadIdx.x&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int rows=(small || shared) ? R*waves : R;
    int rowOffset=(small || shared) ? R*wave : 0;
    int step=(small || shared) ? 64 : waves*64;
    int start=(small || shared) ? 0 : wave*64;
    f4* scratch=buf+(small?8*pitch:0);
    f4* tmp=scratch+wave*64*R;
    unsigned* slot=reinterpret_cast<unsigned*>(scratch+64*R-1);
    Queue q{ws,unsigned(jobs+gridDim.x-1),threadIdx.x==0};
    q.request();
    int id=q.broadcast(slot);
    if (id>=jobs) return;
    if constexpr (small) {
        for (int i=threadIdx.x;i<8*pitch;i+=blockDim.x) {
            int b=(i>>6)&7,k=(i>>9)*64+lane;
            buf[b*pitch+(k^b)]=x[b*pitch+k];
        }
    }
    __syncthreads();

    Stripe<R> s;
    auto address=[&](int ticket) __attribute__((always_inline)) {
        return w+size_t(min(ticket*rows+rowOffset,m-R))*pitch;
    };
    s.template issue<false>(address(id)+start,pitch,lane,tmp,q,start+step>=pitch);
#pragma clang loop unroll(disable)
    while (true) {
        f4 sum[N]={};
        const f4* a=address(id);
#pragma clang loop unroll(disable)
        for (int k=start;k<pitch;k+=step) {
            if (k+step<pitch)
                s.template issue<true>(a+k+step,pitch,lane,tmp,q,k+2*step>=pitch);
            else s.drain(lane,tmp);
            if constexpr (small) {
                int col=lane&7;
#pragma unroll
                for (int i=0;i<8;++i) {
                    int j=packet(lane,i)^col;
                    sum[0]=dot(buf[col*pitch+k+j],tmp[64*col+j],sum[0]);
                }
                exchange();
            } else {
                int col=lane&15, quartet=lane>>4;
                f4 v[16];
#pragma unroll
                for (int i=0;i<16;++i) v[i]=tmp[64*col+((4*i+quartet)^col)];
                exchange();
#pragma unroll
                for (int b=0;b<N;++b) {
                    constexpr int part=16/(shared ? SharedWaves : 1);
                    int off=shared ? wave*part : 0;
                    f4 raw[part];
#pragma unroll
                    for (int r=0;r<part;++r)
                        raw[r]=x[(16*b+off+r)*pitch+k+lane];
#pragma unroll
                    for (int r=0;r<part;++r)
                        tmp[r*64+(lane^(off+r))]=raw[r];
                    if constexpr (shared) __syncthreads();
                    else exchange();
                    const f4* z=shared ? buf+(col/part)*1024+(col%part)*64 : tmp+col*64;
#pragma unroll
                    for (int i=0;i<16;++i)
                        sum[b]=dot(z[(4*i+quartet)^col],v[i],sum[b]);
                    if constexpr (shared) __syncthreads();
                    else exchange();
                }
            }
        }
        if constexpr (!small && !shared) {
#pragma unroll
            for (int b=0;b<N;++b) tmp[64*b+lane]=sum[b];
        }
        int next=q.broadcast(slot);
        if (next<jobs)
            s.template issue<false>(address(next)+start,pitch,lane,tmp,q,start+step>=pitch);
        int row=id*rows+rowOffset;
        if constexpr (small) {
            f4 v=fold(sum[0]);
            if (lane<32 && !(lane&8))
                write4(v,8*(lane>>4)+(lane&7),row,bias,y,m);
        } else {
#pragma unroll
            for (int b=0;b<N;++b) {
                if (shared || wave==b%waves) {
                    f4 v=sum[b];
                    if constexpr (!shared) {
                        v=buf[64*b+lane];
#pragma unroll
                        for (int j=1;j<4;++j)
                            if (j<waves) v+=buf[1024*j+64*b+lane];
                    }
                    int r=min(row,m-16)+(lane&15);
                    if (r>=row) {
                        float off=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
                        for (int j=0;j<4;++j)
                            y[(16*b+4*(lane>>4)+j)*m+r]=__float2bfloat16(v[j]+off);
                    }
                }
            }
        }
        if (next>=jobs) break;
        __syncthreads();
        id=next;
    }
}

struct Plan {
    Layout layout;
    int groups,waves,bytes;
};
int up(int n,int d) { return (n+d-1)/d; }
bool shape(int k,int m,int b) {
    return (b==8 || b==32 || b==64) && k>=512 && k<=32768 && k%512==0 && m>=16 && m<=maxRows;
}
bool plan(Plan& p,int k,int m,int b,int cache,int waves,int groups,int rows,int s,bool guided) {
    if (groups<1 || groups>1024) return false;
    if (b!=8 || cache==3) {
        if (guided || s!=1) return false;
        if (b==8) {
            if ((waves!=2 && waves!=4 && waves!=8) || rows!=8*waves) return false;
        } else {
            if (waves!=2 && waves!=4) return false;
            if (cache==0) {
                if (rows!=16 || waves>k/512) return false;
            } else if (cache!=4 || rows!=16*waves) return false;
        }
        int bytes=b==8 ? k*16+waves*8192 : waves*16384;
        if (bytes>limit) return false;
        p={{k/8,m,1,0,0,0,0,up(m,rows)},groups,waves,bytes};
        return true;
    }
    if (waves<4 || waves>10 || waves==9 ||
        (rows!=16 && rows!=32 && rows!=64) || (guided && rows!=64) ||
        (s!=1 && s!=2 && s!=4) || k/512/s<waves) return false;
    if (cache<0 || cache>2 || (cache!=1 && waves>8)) return false;
    if (cache && (s!=1 || cache*waves!=k/512)) return false;
    if (s>1 && size_t(up(m,8))*8*32*s>sizeof(Workspace::parts)) return false;
    int bytes=waves*8192;
    if (bytes>limit) return false;
    int tiles=up(m,8),full=rows/8,tail=2;
    int reserve=guided ? std::min(tiles/2,tail*up(groups,s)) : 0;
    int cut=(tiles-reserve)/full;
    if (guided && !cut) return false;
    int jobs=s*(cut+up(tiles-cut*full,tail));
    int shift=(s==4 ? 2 : s==2 ? 1 : 0);
    p={{k/8,m,s,shift,full,tail,cut,jobs},groups,waves,bytes};
    return true;
}
template<int T>
int launch(Plan p,int b,int cache,hipStream_t stream,const f4* w,const f4* x,
           const bf* bias,bf* y) {
#define RUN(C,S) hipLaunchKernelGGL((local<C,S,T>),p.groups,p.waves*64,p.bytes, \
                    stream,w,x,bias,y,workspace,p.layout)
#define TEAM(B,W) hipLaunchKernelGGL((team<B,W>),p.groups,p.waves*64,p.bytes, \
                    stream,w,x,bias,y,workspace,p.layout.m,p.layout.pitch,p.layout.jobs)
    if (b==32) {
        if (!cache) TEAM(32,0);
        else if (p.waves==2) TEAM(32,2);
        else TEAM(32,4);
    } else if (b==64) {
        if (!cache) TEAM(64,0);
        else if (p.waves==2) TEAM(64,2);
        else TEAM(64,4);
    } else if (cache==3) TEAM(8,0);
    else if (cache==1) RUN(1,false);
    else if (cache==2) RUN(2,false);
    else if (p.layout.splits==1) RUN(0,false);
    else RUN(0,true);
#undef RUN
#undef TEAM
    return int(hipGetLastError());
}
} // namespace

// Once per library instance outside capture. Only counters need initialization.
extern "C" int ck_setup() {
    if (workspace) return 0;
    int dev,bytes;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&bytes,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    void* mem=nullptr;
    e=hipExtMallocWithFlags(&mem,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(mem,0,offsetof(Workspace,parts));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(mem); return int(e); }
    limit=std::min(163840,bytes);
    workspace=static_cast<Workspace*>(mem);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    int count=0;
    char* start=out;
    auto offer=[&](int c,int w,int rows,int s,bool guided=false) {
        for (int g:{cus,up(cus,32)*32}) {
            Plan p;
            if (!plan(p,K,M,B,c,w,g,rows,s,guided) || (gfx==942 && p.bytes>65536)) continue;
            char name[64];
            int n=snprintf(name,sizeof name,"b%dc%d-w%d-g%d-r%d-s%d-%c\n",
                           B,c,w,g,rows,s,guided?'t':'f');
            if (count>=24 || n>=cap || strstr(start,name)) continue;
            memcpy(out,name,n+1);
            out+=n;
            cap-=n;
            ++count;
        }
    };
    if (B!=8) {
        for (int w:{4,2}) {
            offer(0,w,16,1);
            offer(4,w,16*w,1);
        }
    } else if (K>8192) {
        // Both grids must see the four-wave alternative on uneven masks.
        // Two of these groups fit in 64 KiB, versus one eight-wave group.
        for (int s:{1,2,4})
            for (int rows:{16,32,64}) offer(0,8,rows,s);
        offer(0,8,64,4,true);
        for (int s:{1,4}) offer(0,4,32,s);
        for (int s:{1,2}) offer(0,8,64,s,true);
        for (int s:{1,2,4})
            for (int rows:{16,32,64}) offer(0,6,rows,s);
        offer(0,4,32,2);
    } else {
        if (gfx==950)
            for (int w:{8,4,2}) offer(3,w,8*w,1);
        for (int rows:{64,32,16,0}) {
            bool t=rows==0;
            int r=t ? 64 : rows;
            if (K==5120) {
                if (gfx==950) offer(1,10,r,1,t);
                offer(2,5,r,1,t);
            } else if (K==3584) offer(1,7,r,1,t);
            offer(0,K==3584 ? 7 : 8,r,1,t);
            offer(0,4,r,1,t);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!workspace) return -3;
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    int batch,cache,w,g,rows,s;
    char mode,extra;
    Plan p;
    if (sscanf(cfg,"b%2dc%1d-w%2d-g%4d-r%2d-s%1d-%c%c",&batch,&cache,&w,&g,&rows,&s,&mode,&extra)!=7 || batch!=B ||
        (mode!='f' && mode!='t') || !plan(p,K,M,B,cache,w,g,rows,s,mode=='t')) return -2;
    auto fn=rows==16 ? launch<2> : rows==32 ? launch<4> : launch<8>;
    return fn(p,B,cache,(hipStream_t)stream,(const f4*)A,(const f4*)X,
                  (const bf*)bias,(bf*)Y);
}
