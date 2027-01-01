"""P0 smoke: restriction mechanisms, physical CU map, in-graph placement proof, full-count controls, kernel routing,
and a pilot of stock / grid-only timing. Pilot data: judges nothing. One JSON line per fact in --out."""
import argparse
import ctypes
import json
import os
import statistics as S
import subprocess
import sys
import time
import traceback

import torch

import culib
from engine import Bench, Variant


def main(a):
    f = open(a.out, 'a')

    def w(kind, **d):
        f.write(json.dumps({'kind': kind, 't': time.time(), **d}, default=str) + '\n')
        f.flush()
        print(kind, json.dumps(d, default=str)[:400], flush=True)

    p = torch.cuda.get_device_properties(0)
    full = p.multi_processor_count
    bdf = f'{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0'
    import vllm
    w('env', device=p.name, arch=p.gcnArchName, cus=full, mem=p.total_memory, bdf=bdf, torch=torch.__version__, hip=torch.version.hip,
      vllm=vllm.__version__, host=os.uname().nodename, hsa_cu_mask=os.environ.get('HSA_CU_MASK'), slurm=os.environ.get('SLURM_JOB_ID'))
    tel = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'telem.py'), '--bdf', bdf,
                            '--out', a.out.replace('.jsonl', '.telem.jsonl')])
    try:
        rec = culib.rec_buffer()
        NATIVE = torch.cuda.Stream()      # a real handle: the default-stream handle is not the stream events record on
        w('native_placement', cus=len(culib.probe(NATIVE.cuda_stream, rec)))
        cmap, bad = culib.cu_map(full, rec)
        w('cu_map', ok=len(set(cmap.values())) == full, mapped=len(cmap), bad=bad, keys=cmap)
        half, tq = full // 2, full * 3 // 4 // 8 * 8
        for n in (half, tq):
            for alt in (False, True):
                if len(cmap) != full:
                    break
                idx = culib.balanced(n, full, cmap, alt)
                st = culib.raw_stream(idx, full)
                ks = culib.probe(st, rec)
                w('mask_placement', n=n, alt=alt, seen=len(ks), exact=ks == sorted(cmap[i] for i in idx), layout=culib.layout(idx, cmap))
            st = culib.raw_stream(range(n), full)
            w('mask_placement', n=n, contiguous=True, seen=len(culib.probe(st, rec)))
        for n in (half, tq):
            ctx, st, info = ctypes.c_void_p(), ctypes.c_void_p(), (ctypes.c_uint * 5)()
            r = culib.lib.cu_ctx_stream(n, ctypes.byref(ctx), ctypes.byref(st), info)
            d = dict(want=n, error=r, info=list(info))
            if r == 0:
                ks = culib.probe(st.value, rec)
                d.update(seen=len(ks), per_xcd={x: sum(k >> 8 == x for k in ks) for x in range(8)})
            w('exec_ctx', **d)
        # calibration: streaming read and FMA per count
        buf = torch.randint(0, 1000, (1 << 30,), dtype=torch.int32, device='cuda')
        out = torch.zeros(1 << 22, dtype=torch.int32, device='cuda')
        for n in (None, full, tq, half):
            st = NATIVE.cuda_stream if n is None else culib.raw_stream(culib.balanced(n, full, cmap) if cmap else range(n), full)
            s = torch.cuda.ExternalStream(st)
            for wg in (1, 4, 8):
                ts = []
                for _ in range(6):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(s)
                    culib.ck(culib.lib.cu_read(st, buf.data_ptr(), buf.numel() // 4, out.data_ptr(), wg * (n or full), 256, 4))
                    e1.record(s)
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1))
                w('read', n=n, wg_per_cu=wg, tb_s=buf.numel() * 4 / S.median(ts[1:]) / 1e9)
            ts = []
            for _ in range(4):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(s)
                culib.ck(culib.lib.cu_fma(st, out.data_ptr(), 32 * (n or full), 256, 20000))
                e1.record(s)
                e1.synchronize()
                ts.append(e0.elapsed_time(e1))
            w('fma', n=n, tflops=32 * (n or full) * 256 * 20000 * 16 / S.median(ts[1:]) / 1e9)
        del buf, out
        torch.cuda.empty_cache()

        for spec in a.cases.split(','):
            model, B = spec.split(':')
            B = int(B)
            t0 = time.time()
            b = Bench(model, max_batch=B, mem=a.mem)
            w('engine', model=model, B=B, load_s=time.time() - t0, attn=b.backend, async_scheduling=b.async_scheduling,
              block_size=b.eng.vllm_config.cache_config.block_size, weights=[(n, list(x.shape), bi is not None) for n, x, bi in b.weights()[:4] + b.weights()[-1:]])
            vs = [Variant('S_full'), Variant('S_fullmask', full, idx=list(range(full)))]
            for n in (tq, half):
                vs += [Variant(f'S{n}', n, idx=culib.balanced(n, full, cmap)), Variant(f'G{n}', n, idx=culib.balanced(n, full, cmap), cus=n)]
            vs.append(Variant(f'C{half}', half, idx=list(range(half)), cus=half))
            names = ['startup']
            for v in vs:
                t0 = time.time()
                try:
                    b.add(v)
                    names.append(v.name)
                    w('variant', name=v.name, capture_s=time.time() - t0, info=v.info)
                except Exception:
                    w('variant_error', name=v.name, error=traceback.format_exc()[-1500:])
            for n in (full, half):
                idx = culib.balanced(n, full, cmap)
                v = b.add(Variant(f'M{n}', n, idx=idx, mark=True))
                want = sorted(cmap[i] for i in idx)
                b.trial(4096, settle=0)
                sites, r = b.placement(4096)
                w('graph_placement', model=model, B=B, n=n, replays=r['replays'], sites={s: dict(seen=len(k), confined=set(k) <= set(want),
                  exact=k == want) for s, k in sites.items()})
                b.drop(v.name)
            ref = None
            for x in names:
                b.activate(x)
                for _ in range(2):
                    b.trial(4096, settle=0)
            for blk in range(a.blocks):
                for x in names if blk % 2 == 0 else names[::-1]:
                    b.activate(x)
                    r = b.trial(4096)
                    t = r.pop('tokens')
                    ref = ref or t
                    w('trial', model=model, blk=blk, agree=sum(p == q for i, j in zip(t, ref) for p, q in zip(i, j)) / (B * len(ref[0])), **r)
            # kernel routing: one profiled window per variant (instrumented; never a timing)
            for x in ('S_full', f'S{half}', f'G{half}'):
                if x not in names:
                    continue
                try:
                    b.activate(x)
                    from torch.profiler import profile, ProfilerActivity
                    pr = []

                    def win(k):
                        if k == 0:
                            pr.append(profile(activities=[ProfilerActivity.CUDA]))
                            pr[0].__enter__()
                        else:
                            torch.cuda.synchronize()
                            pr[0].__exit__(None, None, None)
                    b.trial(4096, on_window=win)
                    rows = sorted(((e.key[:160], e.count, e.device_time_total) for e in pr[0].key_averages()), key=lambda r: -r[2])[:25]
                    w('profile', model=model, B=B, variant=x, steps=20, rows=rows)
                except Exception:
                    w('profile_error', variant=x, error=traceback.format_exc()[-1500:])
            del b
            import gc
            from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
            gc.collect()
            cleanup_dist_env_and_memory()
            break   # one engine per process
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()
    w('done')


if __name__ == '__main__':
    q = argparse.ArgumentParser()
    q.add_argument('--out', required=True)
    q.add_argument('--cases', default='1.5B:8')
    q.add_argument('--blocks', type=int, default=4)
    q.add_argument('--mem', type=float, default=0.6)
    main(q.parse_args())
