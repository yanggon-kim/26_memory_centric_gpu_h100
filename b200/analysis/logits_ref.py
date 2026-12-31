"""Stock and tuned error against an FP32-matmul reference, P6 cases. Post hoc control; does not replace the preregistered rule."""
import collections, glob, json, sys
N = sys.argv[1] if len(sys.argv) > 1 else "p6"   # p6 or p8
P = sorted(glob.glob(f"b200/runs/*-{N}"))[-1]; o = [f"# Accuracy against an FP32 reference ({N.upper()} cases)", "", "Pooled over 1K/4K prompts and two prompt sets. Only identical prefixes are compared. `ties` = first divergences where the FP32 top-2 gap is at most 0.25.", "",
  "| case | variant | RMS | worst abs diff (4 cells) | divergences | ties | largest gap at a divergence |", "|--|--|--:|--|--:|--:|--:|"]
for c in (("14B-b8", "32B-b8", "32B-b1", "7B-b32") if N == "p6" else ("7B-b8", "7B-b32", "7B-b64", "14B-b8", "32B-b8")):
    d = collections.defaultdict(list)
    try: [d[r["variant"]].append(r) for r in map(json.loads, open(f"{P}/logits_ref-{c}.jsonl"))]
    except FileNotFoundError: continue
    if len(d["T56" if N == "p6" else "T72"]) < 4: continue
    for v, R in d.items():
        n = sum(r["positions"] for r in R); g = [x["ref_top2_gap"] for r in R for x in r["divergences"]]
        o.append(f"| {c} | {v} | {(sum(r['rms']**2*r['positions'] for r in R)/n)**.5:.4f} | {', '.join(f'''{r['max_abs_diff']:.2f}''' for r in R)} | {len(g)} | {sum(x<=.25 for x in g)} | {max(g, default=0):.3f} |")
open(f"b200/analysis/{N}_accuracy.md", "w").write("\n".join(o) + "\n"); print("\n".join(o))
