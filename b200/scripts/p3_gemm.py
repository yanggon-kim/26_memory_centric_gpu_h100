"""P3: BF16 GEMM throughput against SM count. Contexts stay referenced for the whole run; the inline version in p3_trace.py segfaulted."""
import json, sys
import torch
f = open(sys.argv[1], "x"); keep = []
x = torch.randn(8192, 8192, device="cuda").to(torch.bfloat16); y = torch.randn(8192, 8192, device="cuda").to(torch.bfloat16); ref = None
for s in (148, 112, 96, 88, 72, 56, 40):
    ctx = torch.cuda.GreenContext(num_sms=s)
    st = ctx.Stream(); keep.append((ctx, st)); v = []
    torch.cuda.synchronize()
    with torch.cuda.stream(st):
        for _ in range(8):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
            for _ in range(4): z = x @ y
            e1.record(); e1.synchronize(); v.append(4 * 2 * 8192**3 / e0.elapsed_time(e1) / 1e9)
        d = 0.0 if ref is None else (z.float() - ref.float()).abs().max().item(); ok = bool(torch.isfinite(z).all())
        if ref is None: ref = z.clone()
    st.synchronize(); v = sorted(v[2:])
    r = dict(kind="gemm", sms=s, TFLOPs=(v[2] + v[3]) / 2, range=[v[0], v[-1]], finite=ok, max_abs_diff_vs_148=d); f.write(json.dumps(r) + "\n"); f.flush(); print("GEMM", json.dumps(r), flush=True)
