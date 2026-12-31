"""P8 projection choices: the wide search's winner where it beats the P2/P6 choice by at least 0.5% in the final 15-repetition
comparison, otherwise the P2/P6 choice. Same rule at every SM count. Usage: p8_mklock.py old_lock.json out.json ltwide*.jsonl"""
import json, sys
old = json.load(open(sys.argv[1])); R = [r for p in sys.argv[3:] for r in map(json.loads, open(p)) if r["kind"] == "time"]; new = {}
for s in sorted({r["sms"] for r in R}, reverse=True):
    base = old.get(str(s), old["72"]); proj = dict(base["proj"])
    for n in proj:
        q = [r for r in R if r["sms"] == s and r["proj"] == n]; inc = [r["us"] for r in q if r["incumbent"]]
        if q and inc and min(r["us"] for r in q) < .995 * inc[0]: proj[n] = min(q, key=lambda r: r["us"])["cand"]
    new[str(s)] = dict(proj=proj, attn=base["attn"]); print(s, {n: c[1] for n, c in proj.items() if c != base["proj"][n]})
json.dump(new, open(sys.argv[2], "w"), indent=1)
