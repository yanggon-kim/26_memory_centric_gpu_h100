"""Accuracy control: distance of stock and tuned logits from the FP32-GEMM reference. Usage: logits.py <p2 run dir>"""
import glob, json, sys
print("# Accuracy control against FP32 decode GEMMs\n\nRMS and maximum absolute logit difference on identical prefixes; worst over 4K/1K and bridge/held-out prompts. Attention is stock in the reference.\n\n| case | variant | worst RMS | worst max | cells over 0.5 | token divergences | largest reference top-2 gap there |\n|--|--|--:|--:|--:|--:|--:|")
for f in sorted(glob.glob(sys.argv[1] + "/logits_ref-*.jsonl")):
    R = [json.loads(l) for l in open(f)]
    for v in dict.fromkeys(r["variant"] for r in R):
        x = [r for r in R if r["variant"] == v]; d = [e["ref_top2_gap"] for r in x for e in r["divergences"]]
        print(f"| {f.split('logits_ref-')[1][:-6]} | {v} | {max(r['rms'] for r in x):.4f} | {max(r['max_abs_diff'] for r in x):.3f} | {sum(r['max_abs_diff'] > .5 for r in x)}/4 | {len(d)} | {max(d, default=0):.3f} |")
