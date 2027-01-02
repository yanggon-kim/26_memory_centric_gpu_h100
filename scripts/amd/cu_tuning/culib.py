"""ctypes bindings for libcu_lib.so: CU-restricted streams, physical CU map, placement marker."""
import collections
import ctypes
import os

import torch

P, I, L, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_size_t
BIN = os.environ.get('CUT_LIB', '/work1/proj_blaisetine/yanggon/bin/cut')
lib = ctypes.CDLL(f'{BIN}/libcu_lib.so')
for _n, _a in (('cu_stream_mask', [P, I, P]), ('cu_stream_getmask', [P, P, I]), ('cu_stream_destroy', [P]),
               ('cu_ctx_stream', [I, P, P, P]), ('cu_marker', [P, P, I, I, L]), ('cu_read', [P, P, Z, P, I, I, I]),
               ('cu_fma', [P, P, I, I, I])):
    _f = getattr(lib, _n)
    _f.argtypes, _f.restype = _a, I
MARK_BLOCKS, MARK_THREADS, MARK_SPIN = 8 * 304, 256, 200000


def ck(r, what=''):
    if r:
        raise RuntimeError(f'HIP error {r} {what}')


def words(indices, full):
    w = [0] * ((full + 31) // 32)
    for i in indices:
        w[i // 32] |= 1 << (i % 32)
    return w


def raw_stream(indices, full):
    """hipStream_t restricted to the given CU indices (HSA CU-mask bit positions)."""
    w = words(indices, full)
    st = P()
    ck(lib.cu_stream_mask((ctypes.c_uint32 * len(w))(*w), len(w), ctypes.byref(st)), 'hipExtStreamCreateWithCUMask')
    return st.value


def get_mask(st, full):
    n = (full + 31) // 32
    w = (ctypes.c_uint32 * n)()
    ck(lib.cu_stream_getmask(st, w, n), 'hipExtStreamGetCUMask')
    return [i for i in range(full) if w[i // 32] >> (i % 32) & 1]


def rec_buffer():
    return torch.zeros(2 * MARK_BLOCKS, dtype=torch.int32, device='cuda')


def marker(st, rec, spin=MARK_SPIN):
    ck(lib.cu_marker(st, rec.data_ptr(), MARK_BLOCKS, MARK_THREADS, spin), 'marker')


def keys(rec):
    """Distinct physical CUs in a marker record: xcc<<8 | se<<5 | sh<<4 | cu. Empty when the marker never ran."""
    r = rec.cpu().tolist()
    out = set()
    for h, x in zip(r[::2], r[1::2]):
        if h & 0x80000000:
            out.add((x & 15) << 8 | (h >> 13 & 7) << 5 | (h >> 12 & 1) << 4 | (h >> 8 & 15))
    return sorted(out)


def probe(st, rec):
    rec.zero_()
    torch.cuda.synchronize()
    marker(st, rec)
    torch.cuda.synchronize()
    return keys(rec)


def cu_map(full, rec):
    """Physical CU of every mask index, 8 indices (one per XCD) at a time. None for a group that is not one CU per XCD."""
    m, bad = {}, {}
    for j in range(0, full, 8):
        st = raw_stream(range(j, j + 8), full)
        ks = probe(st, rec)
        ck(lib.cu_stream_destroy(st))
        by = {k >> 8: k for k in ks}
        if len(ks) == 8 and sorted(by) == list(range(8)):
            m.update({j + x: by[x] for x in range(8)})
        else:
            bad[j] = ks
    return m, bad


def balanced(n, full, cmap, alt=False):
    """n indices with n/8 per XCD and, within each XCD, shader engines as equal as possible. alt: take the last CUs of
    each engine instead of the first (second balanced placement)."""
    assert n % 8 == 0
    if n == full:
        return list(range(full))
    if os.environ.get('CUT_MIXED') == '1' and n // 8 % 4:        # A27: dies may differ, shader engines of one die may not
        return mixed(n, full, cmap)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, k in sorted(cmap.items(), reverse=alt):
        groups[k >> 8][k >> 5 & 7].append(i)
    out = []
    for x in groups:
        ses, take, j = [list(v) for _, v in sorted(groups[x].items())], [], 0
        while len(take) < n // 8:
            if ses[j % len(ses)]:
                take.append(ses[j % len(ses)].pop(0))
            j += 1
        out += take
    return sorted(out)


def mixed(n, full, cmap):
    """n indices in which every shader engine of a die has the same number of CUs, although dies differ (A27). 152 on 304 CUs
    is 6 dies x 20 and 2 dies x 16. Workgroups are dealt evenly over dies, so this needs kernels that hand out work dynamically."""
    step, lo = 4, n // 8 // 4 * 4
    big = (n - 8 * lo) // step
    assert 8 * lo + big * step == n and 0 <= big < 8
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, k in sorted(cmap.items()):
        groups[k >> 8][k >> 5 & 7].append(i)
    out = []
    for j, x in enumerate(sorted(groups)):
        per = (lo + (step if j < big else 0)) // 4
        for s in groups[x]:
            out += groups[x][s][:per]
    assert len(out) == n
    return sorted(out)


def layout(indices, cmap):
    """CUs per (XCD, shader engine) of an index set."""
    c = collections.Counter((cmap[i] >> 8, cmap[i] >> 5 & 7) for i in indices)
    return {f'x{a}s{b}': v for (a, b), v in sorted(c.items())}


def _burst(s, waiter, buf, full, k=200):
    """us per short launch on stream s; waiter (if any) holds a pending wait on s's last event meanwhile, which is what
    vLLM's async output copy stream does during every decode step."""
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ck(lib.cu_fma(s.cuda_stream, buf.data_ptr(), full, 256, 200000))      # ~1 ms head start so the wait is queued first
    e0.record(s)
    for _ in range(k):
        ck(lib.cu_fma(s.cuda_stream, buf.data_ptr(), full, 256, 50))
    e1.record(s)
    if waiter is not None:
        waiter.wait_event(e1)
        ck(lib.cu_fma(waiter.cuda_stream, buf.data_ptr(), 1, 64, 1))
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / k


def contention(s, waiter, full, reps=3):
    """(median us alone, median us with the waiter pending)."""
    import statistics
    buf = torch.zeros(1024, device='cuda')
    _burst(s, None, buf, full)
    return (statistics.median(_burst(s, None, buf, full) for _ in range(reps)),
            statistics.median(_burst(s, waiter, buf, full) for _ in range(reps)))


def pick_stream(make, waiter, full, tries=12, limit=2.5):
    """First stream from make() whose launches are not slowed by the pending waiter (not on the same hardware pipe).
    Returns stream, log. Rejected streams stay open so that the next one lands on another pipe."""
    log = []
    for _ in range(tries):
        s = make()
        if waiter is None:
            return s, log
        a, b = contention(s, waiter, full)
        log.append((round(a, 2), round(b, 2)))
        if b <= limit * a:
            return s, log
        _keep.append(s)
    raise RuntimeError(f'every stream is slowed by the waiter: {log}')


_keep = []
