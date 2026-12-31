"""Reduced SM counts against two full-GPU baselines: T148 (new kernels allowed) and E148 (existing attention kernel). Same trials, P8 rule and bootstrap."""
import collections, glob, json, os
import numpy as np
from curves import ratio_ci
from tuned import verdict
O = sorted(glob.glob("b200/runs/*-p8"))[-1]; f = lambda t: f"{100*t[0]:+.2f} [{100*t[1]:+.2f}, {100*t[2]:+.2f}]"
print("# Full-GPU baseline with the existing attention kernel\n\nRequested by the owner. E148 = full GPU, same matmul choices, FlashInfer attention. T148 = full GPU with its own best kernels, which are the new attention kernel here. Three fresh starts, separate from the main confirmation. 7B B8, 14B B8 already use the existing attention kernel on the full GPU; for 32B B8 the two differ by 0.03% in selection.\n")
print("| case | E148 ms | T148 ms | SMs | vs existing-kernel full GPU % | verdict | vs best full GPU % | verdict |\n|--|--:|--:|--:|--:|--|--:|--|")
for c in ("7B-b32", "7B-b64"):
    C = collections.defaultdict(lambda: collections.defaultdict(dict)); n = d = 0; P = sorted(glob.glob(f"{O}/base/confirm-{c}-s*.jsonl"))
    if len(P) < 3: continue
    for i, p in enumerate(P):
        for r in map(json.loads, open(p)):
            if r["kind"] != "trial": continue
            n += 1
            if r["clean"]: C[r["variant"]][i][r["block"]] = r["wall_ms"]
            else: d += 1
    m = lambda v: np.median([x for s in C[v].values() for x in s.values()])
    for s in (80, 72):
        a, b = ratio_ci(C[f"T{s}"], C["E148"]), ratio_ci(C[f"T{s}"], C["T148"]); print(f"| {c} ({d}/{n} excluded) | {m('E148'):.4f} | {m('T148'):.4f} | {s} | {f(a)} | {verdict(a)} | {f(b)} | {verdict(b)} |")
