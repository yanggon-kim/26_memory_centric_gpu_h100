"""Every P8 confirmation start pooled (main, base/, sm64/): same locked kernels, same rule and bootstrap. Robustness check on the 3-start verdicts."""
import collections, glob, json
import numpy as np
from curves import ratio_ci
from tuned import verdict
O = sorted(glob.glob("b200/runs/*-p8"))[-1]; f = lambda t: f"{100*t[0]:+.2f} [{100*t[1]:+.2f}, {100*t[2]:+.2f}]"
print("# All confirmation starts pooled\n\nSlowdown against the tuned full GPU of the same start. Main = the three starts used for the headline verdict. Pooled adds later starts with the same locked kernels; it was added after a later start read higher than the main ones at 7B B32.\n")
print("| case | SMs | starts | per start % (median ratio) | main % | main verdict | pooled % | pooled verdict |\n|--|--:|--:|--|--:|--|--:|--|")
for c in ("7B-b32", "7B-b8", "7B-b64", "14B-b8", "32B-b8"):
    P = [p for d in ("", "base/", "sm64/") for p in sorted(glob.glob(f"{O}/{d}confirm-{c}-s?.jsonl"))]; C = collections.defaultdict(lambda: collections.defaultdict(dict))
    for i, p in enumerate(P):
        for r in map(json.loads, open(p)):
            if r["kind"] == "trial" and r["clean"]: C[r["variant"]][i][r["block"]] = r["wall_ms"]
    for s in (80, 72, 64):
        T, F = C[f"T{s}"], C["T148"]; I = [i for i in T if F.get(i)]
        if not I: continue
        per = [100 * (np.median(list(T[i].values())) / np.median(list(F[i].values())) - 1) for i in I]; pick = lambda D, J: {n: D[j] for n, j in enumerate(J)}
        M = [i for i in I if i < 3]; a = ratio_ci(pick(T, M), pick(F, M)) if M else None; b = ratio_ci(pick(T, I), pick(F, I))
        print(f"| {c} | {s} | {len(I)} | {', '.join(f'{x:+.1f}' for x in per)} | {f(a) if a else '-'} | {verdict(a) if a else '-'} | {f(b)} | {verdict(b)} |")
