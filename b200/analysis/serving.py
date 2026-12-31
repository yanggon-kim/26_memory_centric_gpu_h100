"""P6 prefill and serving tables. Medians and ranges over passes with rotated variant order (stock kernels)."""
import collections, glob, json, statistics as st
F = sorted(glob.glob("b200/runs/*-p6/serving-7B*.jsonl")); o = ["# P6 prefill and open-loop serving, Qwen2.5-7B, stock kernels", "", f"Serving passes: {len(F)}. Each cell is the median over passes [min, max]. Offered rates are identical across variants and passes. Tuned kernels are not used because they are fixed to one batch size.", "SLO: first token within 500 ms and at most 15 ms per output token.", ""]
pre = collections.defaultdict(list); sv = collections.defaultdict(list)
for f in F:
    for r in map(json.loads, open(f)):
        if r["kind"] == "prefill": pre[r["L"], r["budget"], r["variant"]].append(r["ms"])
        if r["kind"] == "serve": sv[r["workload"], r["load"], r["budget"], r["variant"]].append(r)
o += ["## Isolated prefill, one request (wall time, 5 repetitions)", "", "| prompt | chunk budget | full ms | 96 SMs | 72 SMs |", "|--:|--:|--:|--:|--:|"]
for L, b in dict.fromkeys(k[:2] for k in pre):
    m = {v: st.median(pre[L, b, v]) for v in ("native", "sm96", "sm72")}; o.append(f"| {L} | {'whole' if b >= L else b} | {m['native']:.1f} | {100*(m['sm96']/m['native']-1):+.1f}% | {100*(m['sm72']/m['native']-1):+.1f}% |")
o += ["", "## Serving", "", "| workload | load | chunk | variant | tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | within SLO | GPU time decode-only |", "|--|--:|--:|--|--:|--:|--:|--:|--:|--:|"]
q = lambda v, n=0: f"{st.median(v):.{n}f} [{min(v):.{n}f}, {max(v):.{n}f}]"
for k, R in sv.items():
    dec = [r["iterations"].get("decode", [0, 0])[1] / sum(x[1] for x in r["iterations"].values()) * 100 for r in R]
    o.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {q([r['tok_s'] for r in R])} | {q([r['ttft_ms'][0] for r in R])} | {q([r['ttft_ms'][2] for r in R])} | {q([r['tpot_ms'][0] for r in R],2)} | {q([100*r['goodput_frac'] for r in R])}% | {st.median(dec):.0f}% |")
open("b200/analysis/p6_serving.md", "w").write("\n".join(o) + "\n")
