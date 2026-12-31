"""Isolated screen: every candidate at every SM count, over rotating distinct weight copies far beyond L2.
Same candidate pool and repetitions at each count. Usage: proj_screen.py out.jsonl model B sms"""
import json, random, sys
import torch
from proj import *
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig, shape_dynamic_skinny_gemm
SHAPES = {"1.5B": dict(qkv=(1536, 2048, 1), o=(1536, 1536, 0), gate_up=(1536, 17920, 0), down=(8960, 1536, 0), lm_head=(1536, 151936, 0)),
          "7B": dict(qkv=(3584, 4608, 1), o=(3584, 3584, 0), gate_up=(3584, 37888, 0), down=(18944, 3584, 0), lm_head=(3584, 152064, 0)),
          "14B": dict(qkv=(5120, 7168, 1), o=(5120, 5120, 0), gate_up=(5120, 27648, 0), down=(13824, 5120, 0), lm_head=(5120, 152064, 0)),
          "32B": dict(qkv=(5120, 7168, 1), o=(5120, 5120, 0), gate_up=(5120, 55296, 0), down=(27648, 5120, 0), lm_head=(5120, 152064, 0))}
if __name__ == "__main__":
    out, model, B, sms = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(s) for s in sys.argv[4].split(",")]
    f = open(out, "x"); torch.manual_seed(0); dev = "cuda"; torch.zeros(1, device=dev)
    ctx = {s: torch.cuda.GreenContext(num_sms=s) for s in sms}; streams = {s: c.Stream() for s, c in ctx.items()}
    ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev); d0 = torch.cuda.default_stream().cuda_stream
    acc = torch.zeros(2000 * 1024, device=dev); cnt = torch.zeros(2000, dtype=torch.int32, device=dev)
    for name, (inn, o, hb) in SHAPES[model].items():
        nb = inn * o * 2; N = max(4, -(-(768 << 20) // nb))
        Ws = [torch.randn(o, inn, device=dev, dtype=torch.float32).mul_(0.02).to(torch.bfloat16) for _ in range(N)]
        Fs = [Frag(W, d0) for W in Ws]; x = torch.randn(B, inn, device=dev).to(torch.bfloat16)
        bias = torch.randn(o, device=dev).to(torch.bfloat16) if hb else None; bp = bias.data_ptr() if hb else None
        y = torch.empty(B, o, device=dev, dtype=torch.bfloat16)
        ref = (x.double() @ Ws[0].double().T + (bias.double() if hb else 0)); tol = None
        cands = {("lt", n): i for n, i in lt_candidates(inn, o, B, hb, [0] + sorted(set(sms))).items()}
        KT = inn // 16; G = -(-o // 128)
        for S in [] if B > 8 else sorted({s for s in (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 24, 32) if s <= KT // 4 and G * s <= 148 * 12 and -(-KT // s) * 256 <= 100000}):
            for U in (4, 8): cands["frag", f"S{S}U{U}"] = (S, U)
        if not hb:
            for bs in (128, 256):
                for opb in (1, 2, 4):
                    for vw, ku in ((8, 1), (8, 2), (4, 2)):
                        cands["skinny", f"b{bs}o{opb}v{vw}u{ku}"] = SkinnyGemmConfig(B, bs, opb, k_unroll=ku, vector_width=vw, static_k=inn)
        def go(k, c, j, st):
            if k[0] == "skinny": y.copy_(shape_dynamic_skinny_gemm(x, Ws[j], c)) if st == d0 else shape_dynamic_skinny_gemm(x, Ws[j], c); return
            if k[0] == "torch": torch.nn.functional.linear(x, Ws[j], bias)
            elif k[0] == "lt": ck(lib.lt_run(c, st, Ws[j].data_ptr(), x.data_ptr(), bp, y.data_ptr(), ws.data_ptr(), ws.numel()))
            else: ck(lib.frag_run(st, Fs[j].P.data_ptr(), x.data_ptr(), bp, y.data_ptr(), acc.data_ptr(), cnt.data_ptr(), inn, o, B, c[0], c[1]))
        cands["torch", "stock"] = 0; bad = set()
        ts = torch.nn.functional.linear(x, Ws[0], bias); base_err = (ts.double() - ref).abs().max().item()
        for k, c in cands.items():
            if k[0] == "torch": continue
            y.zero_()
            try: go(k, c, 0, d0); go(k, c, 0, d0)
            except Exception as ex: bad.add(k); f.write(json.dumps(dict(kind="error", proj=name, cand=k, error=str(ex)[:300])) + "\n"); continue
            torch.cuda.synchronize(); e = (y.double() - ref).abs().max().item()
            if not e <= 1.5 * base_err + 1e-6: bad.add(k)
            f.write(json.dumps(dict(kind="check", proj=name, cand=k, max_err=e, torch_err=base_err, ok=k not in bad)) + "\n")
        for s in sms:
            st = streams[s]; keys = [k for k in cands if k not in bad]; res = {k: [] for k in keys}
            graphs = {}; pool = torch.cuda.graph_pool_handle()
            for k in keys:   # replay from a CUDA graph, as the decoder does; removes host launch cost
                graphs[k] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[k], pool=pool, stream=st):
                    for j in range(N): go(k, cands[k], j, st.cuda_stream)
            with torch.cuda.stream(st):
                for rep in range(8):
                    random.Random(rep).shuffle(keys)
                    for k in keys:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record(); graphs[k].replay(); b.record(); b.synchronize(); res[k].append(a.elapsed_time(b) * 1e3 / N)
            del graphs
            med = {k: sorted(v[1:])[3] for k, v in res.items()}
            for k, v in med.items(): f.write(json.dumps(dict(kind="time", model=model, proj=name, B=B, sms=s, cand=k, us=v, raw=res[k], bytes=nb)) + "\n")
            bl = min((v, k) for k, v in med.items() if k[0] == "lt"); bf = min([(v, k) for k, v in med.items() if k[0] == "frag"] or [(float("nan"), ("", "-"))]); bs_ = min([(v, k) for k, v in med.items() if k[0] == "skinny"] or [(float("nan"), ("", "-"))]); t = med["torch", "stock"]
            print(f"{model} B{B} {name:8s} sm{s:3d} stock {t:7.2f}us ({nb/t/1e6:.2f} TB/s) | lt {bl[0]:7.2f} {bl[1][1]} | frag {bf[0]:7.2f} {bf[1][1]} ({nb/bf[0]/1e6:.2f} TB/s) | skinny {bs_[0]:7.2f} {bs_[1][1]} bad={len(bad)}", flush=True)
        f.flush(); del Ws, Fs
