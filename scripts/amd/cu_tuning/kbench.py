"""Isolated benchmark of candidate kernel libraries at full and ~half CUs (no vLLM engine). Real shapes, rotating weights larger
than every cache, captured graph on a CU-masked stream, FP64 check. Library ABI (one .hip file = one library):
  int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap)   newline-separated configs, returns count
  int ck_run(void* stream,const char* cfg,const void* A,const void* X,const void* bias,void* Y,int M,int K,int B,void* scratch,size_t bytes)
"""
import argparse
import ctypes
import json
import statistics as S

import torch

import common
import culib
from tune import graph_ms

P, I = ctypes.c_void_p, ctypes.c_int
SHAPES = [(5120, 55296), (27648, 5120), (5120, 7168), (5120, 5120), (3584, 37888), (18944, 3584), (3584, 4608), (3584, 3584), (5120, 152064)]


def load(name):
    l = ctypes.CDLL(f'{culib.BIN}/lib{name}.so')
    l.ck_candidates.argtypes, l.ck_candidates.restype = [I, I, I, I, I, ctypes.c_char_p, I], I
    if hasattr(l, 'ck_setup'):           # own buffers and counters, allocated outside graph capture
        culib.ck(l.ck_setup(), 'ck_setup')
    l.ck_run.argtypes, l.ck_run.restype = [P, ctypes.c_char_p] + [P] * 4 + [I, I, I, P, ctypes.c_size_t], I
    return l


def cands(l, K, M, B, n, gfx):
    b = ctypes.create_string_buffer(1 << 16)
    l.ck_candidates(K, M, B, n, gfx, b, len(b))
    return [x for x in b.value.decode().split('\n') if x]


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    gfx = int(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0][3:])
    counts = [x if x.endswith('m') else int(x) for x in a.counts.split(',')] if a.counts else [full, {304: 152, 256: 128}[full]]
    import kernels
    kernels.buffers(8)
    libs = {n: load(n) for n in a.libs.split(',') if n}
    gen = torch.Generator(device='cuda').manual_seed(3)
    pool = (torch.randn(a.pool << 29, device='cuda', dtype=torch.bfloat16, generator=gen).mul_(0.02))[a.offset // 2:]       # weights
    scratch = torch.zeros(256 << 20, dtype=torch.uint8, device='cuda')
    st = {n: torch.cuda.ExternalStream(culib.raw_stream(culib.mixed(int(n[:-1]), full, cmap) if isinstance(n, str) else culib.balanced(n, full, cmap), full)) for n in counts}
    num = lambda n: int(n[:-1]) if isinstance(n, str) else n           # '152m': 152 CUs in the mixed placement (A27)
    for B in map(int, a.B.split(',')):
        for K, M in SHAPES if not a.shapes else [tuple(map(int, s.split('x'))) for s in a.shapes.split(',')]:
            reps = max(2, min(a.reps, pool.numel() // (K * M)))
            Ws = [pool[i * K * M:(i + 1) * K * M].view(M, K) for i in range(reps)]
            X = torch.randn(B, K, device='cuda', dtype=torch.bfloat16, generator=gen)
            bias = torch.randn(M, device='cuda', dtype=torch.bfloat16, generator=gen) if M in (7168, 4608) else None
            ref = X.double() @ Ws[0].double().T + (bias.double() if bias is not None else 0)
            for n in counts:
                fs = {}
                for c in kernels.gemm_candidates(K, M, B, bias is not None, sorted({num(n) for n in counts}, reverse=True)):
                    if c[0] not in ('sg', 'ck'):
                        fs[' '.join(map(str, c))] = (lambda W, c=c: torch.nn.functional.linear(X, W, bias)) if c[0] == 'stock' else (lambda W, c=c: kernels.hooks.GEMM[c[0]](X, W, bias, c[1:]))
                for ln, l in libs.items():
                    for cfg in dict.fromkeys(c for m in ([num(n), num(n) // 32 * 32 + 32, num(n) // 32 * 32] if num(n) % 32 else [num(n)]) for c in cands(l, K, M, B, m, gfx)):
                        def f(W, l=l, cfg=cfg):
                            y = torch.empty(B, M, dtype=torch.bfloat16, device='cuda')
                            r = l.ck_run(torch.cuda.current_stream().cuda_stream, cfg.encode(), W.data_ptr(), X.data_ptr(), bias.data_ptr() if bias is not None else None, y.data_ptr(), M, K, B,
                                         scratch.data_ptr(), scratch.numel())
                            if r:
                                raise RuntimeError(f'ck_run {r}')
                            return y
                        fs[f'{ln}:{cfg}'] = f
                res, tol = [], None
                for nm, f in fs.items():
                    try:
                        with torch.inference_mode(), torch.cuda.stream(st[n]):
                            y = f(Ws[0])
                        torch.cuda.synchronize()
                        e = float((y.double() - ref).abs().max() / ref.abs().max())
                        tol = max(4 * e, 0.02) if tol is None else tol
                        if not e <= tol and not nm.startswith('ckDiag'):       # diagnostics compute nothing
                            w('bad', B=B, K=K, M=M, n=n, cand=nm, err=e)
                            continue
                        res.append([graph_ms(st[n], lambda: [f(W) for W in Ws], 3) * 1e3 / reps, nm])
                    except Exception as ex:
                        w('error', B=B, K=K, M=M, n=n, cand=nm, error=str(ex)[:200])
                res.sort()
                top = []
                lib_best = [r for r in res if ':' not in r[1]][:1]
                for _, nm in res[:5] + lib_best:
                    if nm not in [t[1] for t in top]:
                        us = S.median(graph_ms(st[n], lambda: [fs[nm](W) for W in Ws], 5) for _ in range(3)) * 1e3 / reps
                        top.append([us, nm])
                top.sort()
                w('kb', B=B, K=K, M=M, n=n, top=top, all=res)
                lb = min(t for t in top if ':' not in t[1])
                mine = [t for t in top if ':' in t[1]] or [r for r in res if ':' in r[1]][:1]
                print(f'KB B{B} {K}x{M} n={n} library {lb[0]:.1f} us {K * M * 2 / lb[0] / 1e6:.2f} TB/s ({lb[1]}) | custom', ' ; '.join(f'{t[0]:.1f} us {K * M * 2 / t[0] / 1e6:.2f} TB/s {t[1]}' for t in mine[:4]), flush=True)
    for l in open(a.out):
        x = json.loads(l)
        if x['kind'] in ('bad', 'error'):
            print('REJECT', {k: v for k, v in x.items() if k != 't'})
    w('done')
    tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pool', type=int, default=40, help='GB of distinct weights; 3 GB understates gfx942 times by 5-9%%')
    p.add_argument('--offset', type=int, default=0, help='byte offset of the weight base address')
    p.add_argument('--reps', type=int, default=64)
    p.add_argument('--libs', required=True)
    p.add_argument('--B', default='8')
    p.add_argument('--counts', default='', help='CU counts; default full and half; 152m = mixed placement')
    p.add_argument('--shapes', default='')
    p.add_argument('--out', required=True)
    main(p.parse_args())
