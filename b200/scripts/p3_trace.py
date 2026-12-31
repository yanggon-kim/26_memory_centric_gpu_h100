"""P3: CUPTI step breakdown for stock/tuned variants, and BF16 GEMM ceilings per SM count. Instrumented; not headline timing."""
import argparse, collections, json, re
import tuned; tuned.install()
from engine import Bench, Variant
from run_tuned import materialize
from proj_screen import SHAPES
import torch
from torch.profiler import profile, ProfilerActivity

def intervals_union(iv):
    t, end = 0.0, -1e30
    for a, b in sorted(iv):
        if b > end: t += b - max(a, end); end = b
    return t

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--B", type=int, required=True); p.add_argument("--L", type=int, default=4096)
    p.add_argument("--lock", required=True); p.add_argument("--sms", default="112,96,72,56"); p.add_argument("--out", required=True); p.add_argument("--gemm", action="store_true"); a = p.parse_args()
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, capture_sizes=[a.B], mem=0.75, **(dict(max_num_batched_tokens=a.B * a.L) if a.B * a.L > 32768 else {})); ws = tuned.model_weights(b); lock = json.load(open(a.lock)); f = open(a.out, "x")
    layers = b.eng.vllm_config.model_config.hf_config.num_hidden_layers
    def cfg(n, s, l):
        d = materialize(l["proj"], a.model, a.B); tuned.prepare(ws, [d], a.B); return b.add(Variant(n, s, patch=lambda: tuned.use(b, d, sm_target=l["attn"][1], paged_backend=l["attn"][0])))
    b.add(Variant("S148", None)); cfg("T148", 148, lock["148"]); names = ["S148", "T148"]
    for s in map(int, a.sms.split(",")): b.add(Variant(f"S{s}", s)); cfg(f"X{s}", s, lock["148"]); cfg(f"T{s}", s, lock[str(s)]); names += [f"S{s}", f"X{s}", f"T{s}"]
    order = ["qkv", "o", "gate_up", "down"]
    for n in names:
        b.activate(n); [b.trial(a.B, a.L, settle=0) for _ in range(3)]
        with profile(activities=[ProfilerActivity.CUDA]) as pr: b.trial(a.B, a.L)
        pr.export_chrome_trace("build/p3.json")
        ks = sorted([(e["ts"], e["dur"], e["name"], tuple(e["args"].get("grid", ())), e["args"].get("stream")) for e in json.load(open("build/p3.json"))["traceEvents"] if e.get("cat") == "kernel"])
        g = [i for i, k in enumerate(ks) if k[2] == "_gumbel_sample_kernel"]; ks = ks[g[3] + 1: g[23] + 1]; steps = 20
        t, c = collections.Counter(), collections.Counter(); mm = 0; detail = {}
        for ts, du, nm, gr, st in ks:
            if "splitKreduce" in nm: k = "matmul:" + last + "(reduce)"
            elif "nvjet" in nm or "skinny" in nm.lower() or "fragK" in nm or "cublas" in nm.lower() or "cute" in nm.lower():
                idx = mm % (4 * layers + 1); last = "lm_head" if idx == 4 * layers else order[idx % 4]; k = "matmul:" + last; mm += 1; detail[last] = (nm[:90], gr)
            elif "fmha" in nm: k = "attention"; detail["attention"] = (nm[:120], gr)
            elif "cache_flash" in nm: k = "kv_write"
            elif nm.startswith("triton"): k = "norm/act/rope"
            else: k = "sampling/other"
            t[k] += du / steps; c[k] += 1 / steps
        span = (ks[-1][0] + ks[-1][1] - ks[0][0]) / steps; busy = intervals_union([(k[0], k[0] + k[1]) for k in ks]) / steps
        r = dict(kind="breakdown", variant=n, sms=b.variants[n].granted, span_us=span, busy_us=busy, gap_us=span - busy, us={k: round(v, 2) for k, v in t.items()}, n=dict(c), kernels=detail, matmuls_per_step=mm / steps, streams=len({k[4] for k in ks}))
        f.write(json.dumps(r) + "\n"); f.flush()
        print("BRK", n, f"span={span:.0f} busy={busy:.0f}", {k: round(v) for k, v in t.items()}, "mm/step", mm / steps, flush=True)
    if a.gemm:
        x = torch.randn(8192, 8192, device="cuda").to(torch.bfloat16); y = torch.randn(8192, 8192, device="cuda").to(torch.bfloat16)
        for s in (148, 112, 96, 88, 72, 56, 40):
            st = torch.cuda.GreenContext(num_sms=s).Stream(); v = []
            with torch.cuda.stream(st):
                for _ in range(8):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
                    for _ in range(4): z = x @ y
                    e1.record(); e1.synchronize(); v.append(4 * 2 * 8192**3 / e0.elapsed_time(e1) / 1e9)
            v = sorted(v[2:]); f.write(json.dumps(dict(kind="gemm", sms=s, TFLOPs=v[3], range=[v[0], v[-1]], finite=bool(torch.isfinite(z).all()))) + "\n"); print("GEMM", s, round(v[3]), "TFLOP/s", flush=True)
