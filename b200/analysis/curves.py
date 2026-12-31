"""Paired hierarchical bootstrap of slowdown versus the native full GPU. Usage: curves.py run.jsonl [...]"""
import collections, json, sys
import numpy as np

def load(paths):
    rows, hdr = [], []
    for i, p in enumerate(paths):
        for l in open(p):
            r = json.loads(l)
            if r["kind"] == "header": hdr.append(r); model = r["model"]; asy = r["async_scheduling"]
            if r["kind"] == "trial": rows.append(dict(r, model=model, async_=asy, file=i))
    return hdr, rows

def ratio_ci(num, den, draws=10000, seed=20261013):
    """num/den: {start: {block: value}}. Ratio of medians; blocks resampled within resampled starts."""
    starts = sorted(set(num) & set(den)); g = np.random.default_rng(seed)
    P = []
    for s in starts:
        k = sorted(set(num[s]) & set(den[s])); P.append((np.array([num[s][x] for x in k]), np.array([den[s][x] for x in k])))
    pt = np.median(np.concatenate([a for a, _ in P])) / np.median(np.concatenate([b for _, b in P]))
    out = np.empty(draws)
    for i in range(draws):
        A, B = [], []
        for j in g.integers(len(P), size=len(P)):
            ix = g.integers(len(P[j][0]), size=len(P[j][0])); A.append(P[j][0][ix]); B.append(P[j][1][ix])
        out[i] = np.median(np.concatenate(A)) / np.median(np.concatenate(B))
    return pt - 1, np.quantile(out, .025) - 1, np.quantile(out, .975) - 1

if __name__ == "__main__":
    hdr, rows = load([x for x in sys.argv[1:] if x[0] != '-'])
    cells = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    sha = collections.defaultdict(collections.Counter); meta = {}
    drop = collections.Counter((r["B"], r["L"], r["variant"]) for r in rows if not r.get("clean", True))
    if "--all" in sys.argv: drop.clear()
    else: rows = [r for r in rows if r.get("clean", True)]
    if drop: print("excluded for clock/throttle:", dict(drop))
    for r in rows:
        k = (r["model"], r["async_"], r["B"], r["L"])
        for m in ("wall_ms", "gpu_period_ms", "gpu_span_ms"): cells[k][r["variant"], m][r["file"]][r["block"]] = r[m]
        sha[k, r["variant"]][r["token_sha"]] += 1; meta[r["variant"]] = r["sms"]
    for k, c in cells.items():
        ref = sha[k, "native"].most_common(1)[0][0]
        print(f"\n### {k[0]} B{k[2]}/L{k[3]} {'async' if k[1] else 'sync'}  starts={len(c['native','wall_ms'])}")
        print("| variant | SMs | % | wall ms | GPU period ms | GPU span ms | tok/s | slowdown % [95% CI] | tokens = native |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|")
        for v in sorted({x for x, _ in c}, key=lambda v: (-meta[v], v != 'native', v)):
            med = {m: np.median([y for s in c[v, m].values() for y in s.values()]) for m in ("wall_ms", "gpu_period_ms", "gpu_span_ms")}
            d, lo, hi = ratio_ci(c[v, "wall_ms"], c["native", "wall_ms"])
            n = sum(sha[k, v].values())
            print(f"| {v} | {meta[v]} | {100*meta[v]/148:.1f} | {med['wall_ms']:.4f} | {med['gpu_period_ms']:.4f} | {med['gpu_span_ms']:.4f} | {1e3*k[2]/med['wall_ms']:.0f} | {100*d:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {sha[k,v][ref]}/{n} |")
