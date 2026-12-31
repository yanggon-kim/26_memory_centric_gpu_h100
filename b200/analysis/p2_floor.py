"""Host-noise guard (usage: p2_floor.py run_dir [ratios.json]): a paired-median pass is void if the ratio of per-start fastest trials exceeds 5% in any start."""
import collections, glob, json, sys
J = sys.argv[2] if len(sys.argv) > 2 else "b200/analysis/p2_ratios.json"
R = json.load(open(J)); d = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/confirm-*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "trial" and r["clean"]: d[f.split("confirm-")[1].split("-b")[0], r["B"], r["L"], r["corpus"], r["start"], r["variant"]].append(r["gpu_period_ms"])
print("| model | B | L | corpus | SMs | fair T/T(F) % [95% CI] | fastest-trial ratio per start % | verdict |\n|--|--:|--:|--|--:|--:|--|--|")
for r in R:
    m = r["model"].split("-")[1] if "-" in r["model"] else r["model"]; k = (m, r["B"], r["L"], r["corpus"])
    fl = [100 * (min(d[*k, s, f"T{r['sms']}"]) / min(d[*k, s, "T148"]) - 1) for s in range(4) if d.get((*k, s, "T148"))]
    assert fl, k; r["floor_pct"] = fl; r["verdict_guarded"] = "void: noisy baseline" if r["verdict"] == "pass" and max(fl) > 5 else r["verdict"]
    print(f"| {m} | {k[1]} | {k[2]} | {k[3]} | {r['sms']} | {r['fair']} | {', '.join(f'{x:+.1f}' for x in fl)} | {r['verdict_guarded']} |")
json.dump(R, open(J, "w"), indent=1)
