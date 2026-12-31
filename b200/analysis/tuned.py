"""P2 ratios with paired hierarchical bootstrap. Usage: tuned.py [--json=out.json] confirm*.jsonl"""
import collections, json, sys
import numpy as np
from curves import ratio_ci
def verdict(ci, limit=.05):
    """ci = (point, low, high), unrounded."""
    return "pass" if ci[2] <= limit else "fail" if ci[1] > limit else "inconclusive"

if __name__ == "__main__":
    C = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict))); A = collections.defaultdict(list); drop = collections.Counter()
    dst = [a[7:] for a in sys.argv[1:] if a.startswith("--json=")] or ["b200/analysis/p2_ratios.json"]
    for i, p in enumerate(a for a in sys.argv[1:] if not a.startswith("--json=")):
        for l in open(p):
            r = json.loads(l)
            if r["kind"] == "header": m = r["model"]
            if r["kind"] != "trial": continue
            k = (m, r["B"], r["L"], r["corpus"])
            if r["agree"] is not None: A[k, r["variant"]].append(r["agree"])
            if not r["clean"]: drop[k] += 1; continue
            C[k][r["variant"]][i][r["block"]] = r["wall_ms"]
    f = lambda t: f"{100*t[0]:+.2f} [{100*t[1]:+.2f}, {100*t[2]:+.2f}]"
    out = []
    for k, c in C.items():
        med = {v: np.median([x for s in d.values() for x in s.values()]) for v, d in c.items()}
        print(f"\n### Qwen2.5-{k[0]} B{k[1]}/L{k[2]} {k[3]} starts={len(c['S148'])} excluded={drop[k]}")
        print(f"S(F)={med['S148']:.4f} ms, T(F)={med['T148']:.4f} ms, full tuning T(F)/S(F)-1 = {f(ratio_ci(c['T148'], c['S148']))} %\n")
        print("| SMs | % | S(s) ms | X(s) ms | T(s) ms | stock S/S(F) % | practical T/S(F) % | **fair T/T(F) %** | frozen X/T(F) % | retuned T/X % | T token agreement | verdict 5% |\n|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|")
        for s in sorted({int(v[1:]) for v in c} - {148}, reverse=True):
            S, X, T = f"S{s}", f"X{s}", f"T{s}"
            if not (c.get(S) and c.get(X) and c.get(T)): print(f"| {s} | incomplete |"); continue
            fair = ratio_ci(c[T], c["T148"])
            v = verdict(fair)
            print(f"| {s} | {100*s/148:.1f} | {med[S]:.4f} | {med[X]:.4f} | {med[T]:.4f} | {f(ratio_ci(c[S], c['S148']))} | {f(ratio_ci(c[T], c['S148']))} | **{f(fair)}** | {f(ratio_ci(c[X], c['T148']))} | {f(ratio_ci(c[T], c[X]))} | {100*np.mean(A[k, T]):.1f}% | {v} |")
            out.append(dict(model=k[0], B=k[1], L=k[2], corpus=k[3], sms=s, fair=fair, stock=ratio_ci(c[S], c["S148"]), practical=ratio_ci(c[T], c["S148"]), ms={x: med[x] for x in ("S148", "T148", S, X, T)}, verdict=v))
    json.dump(out, open(dst[0], "w"), indent=1)
