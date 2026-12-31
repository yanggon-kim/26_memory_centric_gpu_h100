"""P7 table from gate-passing windows. Usage: energy.py energy-*.jsonl"""
import collections, json, statistics as st, sys
print("# P7 gross board energy during pure decode\n\nMedian [min, max] over valid windows of one engine start. Whole-board energy; no idle subtraction.")
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]; d = collections.defaultdict(list); n = collections.Counter(r["variant"] for r in R)
    for r in R:
        if r["gate_ok"]: d[r["variant"]].append(r)
    if not d: print(f"\n## {f}: no valid window"); continue
    print(f"\n## {R[0]['model']} B{R[0]['B']}, prompt {R[0]['L']}, {R[0]['steps']} steps\n\n| variant | valid/tried | J/token | vs S148 % | vs T148 % | mean W | step ms | max method difference % |\n|--|--:|--:|--:|--:|--:|--:|--:|")
    m = lambda v, k: st.median(r[k] for r in d[v]); K = "J_per_token_counter"
    for v in sorted(n, key=lambda v: (-int(v[1:]), v)):
        if v not in d: print(f"| {v} | 0/{n[v]} | NA | NA | NA | NA | NA | NA |"); continue
        x = [r[K] for r in d[v]]; q = lambda b: f"{100 * (m(v, K) / m(b, K) - 1):+.1f}" if b in d else "NA"
        print(f"| {v} | {len(x)}/{n[v]} | {m(v, K):.4f} [{min(x):.4f}, {max(x):.4f}] | {q('S148')} | {q('T148')} | {m(v, 'mean_W'):.0f} | {m(v, 'wall_ms'):.3f} | {100 * max(r['rel_diff'] for r in d[v]):.1f} |")
