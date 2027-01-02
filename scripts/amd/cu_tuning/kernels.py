"""Kernel families for hooks.py: candidates, resolution outside graph capture, and launches.

GEMM choices (tuples stored in lock files):
  ('stock',)                       vLLM's own dispatch
  ('wv', cus)                      vLLM wvSplitK sized for `cus` (B <= 5)
  ('lt', 'idx@target/sched')       hipBLASLt solution idx from the heuristic asked for `target` CUs, StreamK mode `sched`
  ('sg', grid, W, U, waves)        custom skinny GEMM (sg_lib.hip), B multiple of 4
  ('ck', library, config)          round-three kernels with the ck_* interface (ckStage, ckFlow, ckFlowK, ckX, ckTeam, ckTeam2, ckOne)
  ('fp32',)                        accuracy reference, never timed
Attention choices: ('stock',) or ('gqa', W, U, split) (at_lib.hip).
"""
import ctypes
import os

import torch

import culib
import hooks

P, I, L, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_size_t
lt = ctypes.CDLL(f'{culib.BIN}/liblt_lib.so')
sg = ctypes.CDLL(f'{culib.BIN}/libsg_lib.so')
at = ctypes.CDLL(f'{culib.BIN}/libat_lib.so')
for _f, _a, _r in ((lt.lt_error, [], ctypes.c_char_p), (lt.lt_total, [], I), (lt.lt_name, [I], ctypes.c_char_p), (lt.lt_kernel, [I], ctypes.c_char_p),
                   (lt.lt_workspace, [I], Z), (lt.lt_enumerate, [I, I, I, I, I, I, I, Z], I), (lt.lt_run, [I] + [P] * 6 + [Z], I),
                   (sg.sg_run, [P] * 5 + [I] * 7, I), (at.gqa_alloc, [Z, P], I), (at.gqa_zero, [P, Z], I), (at.gqa_run, [P] * 7 + [I] * 4 + [L, L, ctypes.c_float, I, I, I, P, P], I)):
    _f.argtypes, _f.restype = _a, _r
WS_BYTES = 256 << 20
CK = {}
for _n in ('ckStage', 'ckFlow', 'ckFlowK', 'ckX', 'ckTeam', 'ckTeam2', 'ckOne', 'ckBig', 'ckHalf', 'ckPre', 'ckDyn', 'ckLean', 'ckLean2', 'ckLeanB', 'ckWideB', 'ckWideB2', 'ckLean3'):
    if os.path.exists(f'{culib.BIN}/lib{_n}.so'):
        CK[_n] = ctypes.CDLL(f'{culib.BIN}/lib{_n}.so')
        CK[_n].ck_candidates.argtypes, CK[_n].ck_candidates.restype = [I, I, I, I, I, ctypes.c_char_p, I], I
        CK[_n].ck_run.argtypes, CK[_n].ck_run.restype = [P, ctypes.c_char_p] + [P] * 4 + [I, I, I, P, Z], I
PER = 12            # heuristic results kept per (target, sched) query
_lt, _seen, _buf = {}, set(), {}


def buffers(B, hkv=8, max_split=64, g=7):
    for l in CK.values():
        if hasattr(l, 'ck_setup') and not hasattr(l, 'ready'):
            culib.ck(l.ck_setup(), 'ck_setup')
            l.ready = True
    if 'ws' not in _buf:
        _buf['ws'] = torch.zeros(WS_BYTES, dtype=torch.uint8, device='cuda')
    need = B * hkv * max_split * g * 132
    if 'gp' not in _buf or _buf['n'] < need:
        h = ctypes.c_void_p()
        culib.ck(at.gqa_alloc(4 * need + 65536, ctypes.byref(h)), 'gqa_alloc')      # uncached: no L2 flush needed between dies
        _buf['gp'], _buf['cnt'], _buf['n'], _buf['groups'] = h.value + 65536, h.value, need, B * hkv
        culib.ck(at.gqa_zero(h.value, 65536), 'gqa_zero')


def lt_query(inn, out, B, bias, target, sched):
    """Names offered by the heuristic for one target and mode (registered once per process)."""
    k = (inn, out, B, bool(bias), target, sched)
    if k not in _seen:
        _seen.add(k)
        a = lt.lt_total()
        n = lt.lt_enumerate(inn, out, B, int(bool(bias)), target, sched, PER, WS_BYTES)
        if n < 0:
            raise RuntimeError(lt.lt_error().decode())
        for i in range(a, a + n):
            _lt[k[:4] + (lt.lt_name(i).decode(),)] = i
    return [nm for (*kk, nm) in _lt if tuple(kk) == k[:4] and nm.endswith(f'@{target}/{sched}')]


def prepare(proj, B, biased):
    """Resolve hipBLASLt choices before capture. biased: {(in, out): bool}."""
    buffers(B)
    for (i, o), ch in proj.items():
        if ch[0] == 'lt':
            tg, sc = ch[1].split('@')[1].split('/')
            lt_query(i, o, B, biased[i, o], int(tg), int(sc))
            assert (i, o, B, biased[i, o], ch[1]) in _lt, f'unresolved {ch} for {(i, o)}'


def f_lt(x, w, bias, p):
    k = (w.shape[1], w.shape[0], x.shape[0], bias is not None, p[0])
    y = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    x = x.contiguous()
    r = lt.lt_run(_lt[k], torch.cuda.current_stream().cuda_stream, w.data_ptr(), x.data_ptr(), bias.data_ptr() if bias is not None else None, y.data_ptr(),
                  _buf['ws'].data_ptr(), WS_BYTES)
    if r:
        raise RuntimeError(f'lt_run {r} {lt.lt_error().decode()}')
    return y


def f_wv(x, w, bias, p):
    from vllm import _custom_ops as ops
    return ops.wvSplitK(w, x, p[0], bias)


def f_sg(x, w, bias, p):
    y = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    x = x.contiguous()
    grid, W, U, wv = p
    r = sg.sg_run(torch.cuda.current_stream().cuda_stream, w.data_ptr(), x.data_ptr(), bias.data_ptr() if bias is not None else None, y.data_ptr(), w.shape[0], w.shape[1],
                  x.shape[0], grid, W, U, wv)
    if r:
        raise RuntimeError(f'sg_run {r}')
    return y


def f_ck(x, w, bias, p):
    y = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype, device=x.device)
    x = x.contiguous()
    r = CK[p[0]].ck_run(torch.cuda.current_stream().cuda_stream, p[1].encode(), w.data_ptr(), x.data_ptr(), bias.data_ptr() if bias is not None else None, y.data_ptr(),
                        w.shape[0], w.shape[1], x.shape[0], _buf['ws'].data_ptr(), WS_BYTES)
    if r:
        raise RuntimeError(f'ck_run {p} {r}')
    return y


def f_fp32(x, w, bias, p):
    return torch.nn.functional.linear(x.float(), w.float(), bias.float() if bias is not None else None).to(x.dtype)


def a_gqa(orig, a, k, p, lib=at):
    out, q, K, V, hkv = a[0], a[4], a[5], a[6], a[7]
    pt, sl = k['block_tables'], k['seq_lens']
    W, U, split = p
    B, H = q.shape[0], q.shape[1]
    assert q.shape[2] == 128 and K.shape[3] == 16 and q.dtype == K.dtype == out.dtype == torch.bfloat16 and k['alibi_slopes'] is None and k['fp8_out_scale'] is None
    assert q.is_contiguous() and out.is_contiguous() and pt.stride(1) == 1 and pt.dtype == sl.dtype == torch.int32 and K.stride() [0]== V.stride()[0]
    assert B * hkv * split * (H // hkv) * 132 <= _buf['n'] and B * hkv <= 16384
    r = lib.gqa_run(torch.cuda.current_stream().cuda_stream, q.data_ptr(), K.data_ptr(), V.data_ptr(), pt.data_ptr(), sl.data_ptr(), out.data_ptr(), B, hkv, H // hkv,
                   pt.stride(0), K.stride(0), K.stride(1), k['scale'], W, U, split, _buf['gp'], _buf['cnt'])
    if r:
        raise RuntimeError(f'gqa_run {r}')


hooks.GEMM.update(lt=f_lt, wv=f_wv, sg=f_sg, ck=f_ck, fp32=f_fp32)
hooks.ATTN.update(gqa=a_gqa)
if os.path.exists(f'{culib.BIN}/libat0_lib.so'):        # the kernel before the store-wait fix, for racefix.py only
    at0 = ctypes.CDLL(f'{culib.BIN}/libat0_lib.so')
    at0.gqa_run.argtypes, at0.gqa_run.restype = at.gqa_run.argtypes, at.gqa_run.restype
    hooks.ATTN.update(gqa0=lambda orig, a, k, p: a_gqa(orig, a, k, p, at0))


def gemm_candidates(inn, out, B, bias, counts):
    """The same list at every CU count: every family is offered every count in `counts` as its target."""
    c = [('stock',)]
    if B <= 5:
        c += [('wv', n) for n in sorted({m * n for n in counts for m in (1, 2)} | {n // 32 * 32 for n in counts})]
    for t in [0] + list(counts):
        for s in (0, 2):
            try:
                c += [('lt', nm) for nm in lt_query(inn, out, B, bias, t, s)]
            except RuntimeError:
                pass
    if B % 4 == 0 and B <= 64:
        for W, per in ((16, (1,)), (8, (1, 2)), (4, (2, 4))):
            for U in (2, 4):
                for n in counts:
                    for g in per:
                        c.append(('sg', n * g, W, U, W))
                        if W == 16:
                            c += [('sg', n, W, U, 8), ('sg', n, W, U, 4)]
    gfx = int(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0][3:])
    for nm, l in CK.items():                    # union of what the library suggests for every count, offered at every count
        for n in counts:
            b = ctypes.create_string_buffer(1 << 16)
            l.ck_candidates(inn, out, B, n, gfx, b, len(b))
            c += [('ck', nm, x) for x in b.value.decode().split('\n') if x]
    return list(dict.fromkeys(c))


def attn_candidates(B, hkv, L):
    """Same list at every count. Waves in total = B * hkv * split * W; keep between 64 and 8192 and at most one tile each."""
    c = [('stock',)]
    tiles = (L + 15) // 16
    for W in (4, 8, 16):
        for U in (1, 2, 3):
            for s in (1, 2, 4, 8, 16, 32, 64):
                if 64 <= B * hkv * s * W <= 8192 and s * W <= tiles:
                    c.append(('gqa', W, U, s))
    return c
