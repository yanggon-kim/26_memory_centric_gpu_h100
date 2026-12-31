"""P4: step time against the victim's delivered-bandwidth ceiling, and conditional break-even. Usage: p4.py sens-*.jsonl"""
import collections, json, math, random, statistics as st, sys
LV = ["idle", "compute", "l2", "hbm_low", "hbm_mid", "hbm_high", "hbm_max"]
def boot(blocks, fn, n=10000):
    rng = random.Random(20261013); ks = list(blocks); v = []
    for _ in range(n): v.append(fn([blocks[rng.choice(ks)] for _ in ks]))
    v.sort(); return v[int(.025 * n)], v[int(.975 * n) - 1]
for f in sys.argv[1:]:
    R = [json.loads(l) for l in open(f)]; T = [r for r in R if r["kind"] == "trial"]; h = R[0]["args"]; pf = [r for r in R if r["kind"] == "proof"]
    ok = [r for r in T if not r["pre"]["throttle"] and not r["post"]["throttle"]]; B = collections.defaultdict(dict)
    for r in ok: B[r["block"]][r["level"]] = r
    B = {k: v for k, v in B.items() if len(v) == len(LV)}
    print(f"\n### {h['model']} B{h['B']}/{h['L']} victim {h['victim']} SMs: {len(T)} trials, {len(T) - len(ok)} throttled, {len(B)} complete blocks, tokens match {sum(r['tokens_match'] for r in T)}/{len(T)}, disjoint {pf[0]['disjoint'] if pf else 'MISSING'}")
    if not B: continue
    m = lambda bs, l, k: st.median(b[l][k] for b in bs); all_ = list(B.values())
    print("\n| level | step ms | HBM ceiling TB/s | FMA TFLOP/s | step vs compute control % [95% CI] | E_BW [95% CI] |\n|--|--:|--:|--:|--:|--:|")
    for l in LV:
        d = lambda bs: 100 * (m(bs, l, "gpu_period_ms") / m(bs, "compute", "gpu_period_ms") - 1); lo, hi = boot(B, d); e = "NA"
        if l.startswith("hbm"):
            E = lambda bs: -math.log(m(bs, l, "gpu_period_ms") / m(bs, "compute", "gpu_period_ms")) / math.log(m(bs, l, "ceiling_TBps") / m(bs, "compute", "ceiling_TBps")); a, b = boot(B, E); e = f"{E(all_):.2f} [{a:.2f}, {b:.2f}]"
        print(f"| {l} | {m(all_, l, 'gpu_period_ms'):.3f} | {m(all_, l, 'ceiling_TBps'):.2f} | {m(all_, l, 'fma_TFLOPs'):.1f} | {d(all_):+.2f} [{lo:+.2f}, {hi:+.2f}] | {e} |")
print("\n### Conditional break-even: minimum scalable fraction f (assumed, not measured) that recovers r = T(s)/T(148)\n\n| model | B | L | SMs | r [95% CI] | rho 1.10 | 1.25 | 1.50 | 2.00 |\n|--|--:|--:|--:|--|--:|--:|--:|--:|")
for x in json.load(open("b200/analysis/p2_ratios.json")):
    if x["corpus"] != "bridge" or x["verdict_guarded"].startswith("void") or x["sms"] not in (96, 88, 72, 56): continue
    c = lambda r, p: max(0, (1 - 1 / r) / (1 - 1 / p)); r = [1 + v for v in x["fair"]]
    cell = lambda p: "cannot recover" if c(r[0], p) > 1 else f"{c(r[0], p):.2f} [{c(r[1], p):.2f}, {c(r[2], p):.2f}]"
    print(f"| {x['model']} | {x['B']} | {x['L']} | {x['sms']} | {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] | " + " | ".join(cell(p) for p in (1.1, 1.25, 1.5, 2.0)) + " |")
