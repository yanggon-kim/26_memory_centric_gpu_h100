"""P3 useful-byte roofline proxy and P5 request-pattern diagnosis from committed run data. Physical HBM traffic is NA (no counters)."""
import json, glob
P = glob.glob("b200/runs/*-p3/stream.jsonl")[0].rsplit("/", 1)[0] + "/"
load = lambda f: [json.loads(l) for l in open(P + f)]
S, G = load("stream.jsonl"), {r["sms"]: r["TFLOPs"] for r in load("gemm.jsonl") if r["kind"] == "gemm"}
SM = [148, 112, 96, 88, 72, 56]
# in, out, layers; KV heads, head dim, query heads
M = {"1.5B": (dict(qkv=(1536, 2048), o=(1536, 1536), gate_up=(1536, 17920), down=(8960, 1536), lm_head=(1536, 151936)), 28, 2, 128, 12),
     "7B": (dict(qkv=(3584, 4608), o=(3584, 3584), gate_up=(3584, 37888), down=(18944, 3584), lm_head=(3584, 152064)), 28, 4, 128, 28)}
A = [r for r in S if r["kind"] == "hbm_read"]
bw = {s: max(r["total_GBps"] for r in A if r["sms"] == s) / 1e3 for s in SM}
o = ["# P3 roofline (useful-byte proxy) and step breakdown", "", "HBM counters were denied: physical HBM bytes, utilization and read amplification are **NA**. Bytes are logical (each weight once per step, past KV read once).",
     "Kernel times come from an instrumented trace; they are not the P2 timings.", "", "## Measured ceilings", "", "| SMs | BF16 GEMM TFLOP/s | best HBM read TB/s | ridge FLOP/B |", "|--:|--:|--:|--:|"]
o += [f"| {s} | {G[s]:.0f} | {bw[s]:.2f} | {G[s]/bw[s]:.0f} |" for s in SM]
for m, B in (("7B", 8), ("7B", 1), ("1.5B", 8), ("1.5B", 1)):
    sh, nl, kvh, hd, qh = M[m]; rows = {r["variant"]: r for r in load(f"breakdown-{m}-b{B}.jsonl") if r["kind"] == "breakdown"}
    by = {k: a * b * 2 * (1 if k == "lm_head" else nl) for k, (a, b) in sh.items()}; by["attention"] = 2 * B * kvh * 4096 * hd * 2 * nl
    fl = {k: v * B for k, v in by.items() if k != "attention"}; fl["attention"] = 4 * B * qh * 4096 * hd * nl
    o += ["", f"## {m} B{B}/4096: useful TB/s per component (share of that SM count's best streaming rate)", "", f"Logical bytes per step {sum(by.values())/1e9:.2f} GB. Ideal time uses max(FLOP/C_s, bytes/BW_s) per component.", "",
          "| variant | " + " | ".join(by) + " | busy us | matmul+attention us | ideal us |", "|--|" + "--:|" * (len(by) + 3)]
    for v, r in rows.items():
        s = r["sms"]
        if s not in bw: continue
        t = {k: sum(x for n, x in r["us"].items() if n in (k, "matmul:" + k, "matmul:" + k + "(reduce)", k + "(reduce)")) for k in by}
        ideal = sum(max(fl[k] / G[s] / 1e6, by[k] / bw[s] / 1e6) for k in by)
        o.append(f"| {v} | " + " | ".join(f"{by[k]/t[k]/1e6:.2f} ({by[k]/t[k]/1e6/bw[s]*100:.0f}%)" if t[k] else "NA" for k in by) + f" | {r['busy_us']:.0f} | {sum(t.values()):.0f} | {ideal:.0f} |")
open("b200/analysis/p3_roofline.md", "w").write("\n".join(o) + "\n"); print("\n".join(o))
g = lambda s, w, u, b, sc=False: next(r["total_GBps"] / 1e3 for r in A if (r["sms"], r["width"], r["unroll"], r["blocks_per_sm"], r["scattered"]) == (s, w, u, b, sc))
q = ["# P5 request-pattern diagnosis", "", "Same 4 GiB address set and useful bytes in every row; only the way requests are issued changes. TB/s.", "", "| pattern | " + " | ".join(f"{s} SMs" for s in SM) + " | 72 vs 148 |", "|--|" + "--:|" * (len(SM) + 1)]
for n, a in (("16 B, 1 load in flight, 1 block/SM", (16, 1, 1)), ("16 B, 4 loads, 2 blocks/SM", (16, 4, 2)), ("16 B, 4 loads, 4 blocks/SM", (16, 4, 4)), ("16 B, 4 loads, 4 blocks/SM, scattered", (16, 4, 4, True)), ("16 B, 4 loads, 8 blocks/SM", (16, 4, 8)), ("4 B, 8 loads, 8 blocks/SM", (4, 8, 8))):
    q.append(f"| {n} | " + " | ".join(f"{g(s,*a):.2f}" for s in SM) + f" | {(g(72,*a)/g(148,*a)-1)*100:+.0f}% |")
ch = {s: max(r["total_GBps"] for r in S if r["kind"] == "chase_line_bytes" and r["sms"] == s) / 1e3 for s in SM}
q.append("| dependent pointer chase (line bytes) | " + " | ".join(f"{ch[s]:.2f}" for s in SM) + f" | {(ch[72]/ch[148]-1)*100:+.0f}% |")
q += ["", "## Reading", "",
 "- The HBM read ceiling does not fall with SM count (about 7.3 TB/s from 148 to 72 SMs), but reaching it with fewer SMs needs more loads in flight per SM. With 4 loads x 2 blocks/SM, 72 SMs lose 41%; with 4 loads x 8 blocks/SM they lose nothing.",
 "- Decoder recovery, 7B B8 at 72 SMs (trace, `p3_roofline.md`): attention 2.60 TB/s with the full-GPU split setting (X72), 3.65 with the setting retuned for 72 (T72), 3.81-4.15 at 96-148. Retuned matmuls recover gate/up from 5.64 to 6.04 TB/s against 6.63 at 148.",
 "- This supports 'fewer SMs issue too few parallel requests unless the kernel is retuned'. It does not isolate a hardware unit (address generation, queues or return paths).",
 "- Competing explanations not excluded: L2 slice/port locality per allocation, scheduling waves and tails, launch and barrier overhead in short kernels (qkv, o), and scalar work in attention. Stall counters were denied.",
 "- The pointer chase is higher at 56 than at 72 SMs with one run per point; it is unexplained and not used for any claim.",
 "- Shares slightly above 100% (B1 LM head) mean the synthetic stream is a measured best case, not a hard limit; cache reuse is possible."]
open("b200/analysis/p5_requests.md", "w").write("\n".join(q) + "\n"); print("\n".join(q))
