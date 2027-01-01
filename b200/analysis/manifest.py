"""Rebuild b200/manifest.json for P1+ from committed runs. P0 cases are kept as recorded. Planned cases without data stay planned."""
import collections, glob, json, os
M = json.load(open("b200/manifest.json")); C = {c["id"]: c for c in M["cases"] if c["priority"] == "P0"}; plan = {c["id"]: c for c in M["cases"] if c["priority"] != "P0" and c["status"] == "planned"}
rows = lambda p: [json.loads(l) for l in open(p) if l.strip()]
def put(i, pr, ev, **k): C[i] = dict(id=i, priority=pr, status=k.pop("status", "complete"), evidence=sorted(ev), **k)
g = collections.defaultdict(lambda: dict(t=0, ex=0, ev=set(), starts=set()))
for pr, pat in (("P1", "b200/runs/*-p1/**/*.jsonl"), ("P2", "b200/runs/*-p2/confirm-*.jsonl"), ("P6", "b200/runs/*-p6/confirm-*.jsonl"), ("P6", "b200/runs/*-p6/longctx-*.jsonl"), ("P8", "b200/runs/*-p8/**/confirm-*.jsonl")):
    for p in sorted(glob.glob(pat, recursive=True)):
        if any(x in p for x in ("pilot", "invalid", "failed", "superseded")): continue
        R = rows(p); h = next((r for r in R if r["kind"] == "header"), None)
        if not h: continue
        for r in R:
            if r["kind"] != "trial": continue
            v = r["variant"]; v = v if pr != "P1" else f"sm{r['sms']}" if not r["native"] else "sm148"
            x = g[pr, h["model"], r["B"], r["L"], v]; x["t"] += 1; x["ex"] += not r.get("clean", True); x["ev"].add(p); x["starts"].add(p)
for (pr, m, B, L, v), x in g.items(): put(f"{pr.lower()}-{m.split('-')[1] if '-' in m else m}-b{B}-l{L}-{v}", pr, x["ev"], trials=x["t"], excluded=x["ex"], files=len(x["starts"]))
for p in glob.glob("b200/runs/*-p3/breakdown-*.jsonl"): put("p3-" + os.path.basename(p)[:-6], "P3", [p])
for n in ("stream", "gemm"):
    for p in glob.glob(f"b200/runs/*-p3/{n}.jsonl"): put(f"p3-{n}", "P3", [p])
for p in glob.glob("b200/runs/*-p4/sens-*.jsonl"): put("p4-" + os.path.basename(p)[:-6], "P4", [p], status="complete" if any(r["kind"] == "proof" for r in rows(p)) else "failed")
for p in glob.glob("b200/runs/*-p7/energy-*.jsonl"):
    ok = collections.Counter(r["variant"] for r in rows(p) if r["gate_ok"]); vs = {r["variant"] for r in rows(p)}; put("p7-" + os.path.basename(p)[:-6], "P7", [p], status="complete" if min(ok[v] for v in vs) >= 3 else "failed", valid_windows=dict(ok))
for p in glob.glob("b200/runs/*-p[268]/logits*.jsonl"): k = p.split("-p")[1][0]; put(f"p{k}-" + os.path.basename(p)[:-6], f"P{k}", [p])
for p in glob.glob("b200/runs/*-p8/*.jsonl"):
    if os.path.basename(p).startswith(("g2-", "g3-", "g4-", "gqa-", "ltwide")): put("p8-screen-" + os.path.basename(p)[:-6], "P8", [p], status="failed" if "failed" in p or "stopped" in p else "complete")
for p in glob.glob("b200/runs/*-p6/serving-*.jsonl"): put("p6-" + os.path.basename(p)[:-6], "P6", [p])
for d in glob.glob("b200/runs/*failed*") + glob.glob("b200/runs/*/failed_*") + glob.glob("b200/runs/*/superseded_*"): put("attempt-" + d.split("runs/")[1].replace("/", "-"), "attempt", [d], status="failed", reason="see b200/LIMITATIONS.md")
for i, c in plan.items(): C.setdefault(i, c)
M["cases"] = list(C.values()); json.dump(M, open("b200/manifest.json", "w"), indent=1); print(collections.Counter((c["priority"], c["status"]) for c in M["cases"]))
