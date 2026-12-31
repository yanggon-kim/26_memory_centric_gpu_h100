"""CPU-only checks on statistics, proofs, gates and manifest. Run: python -m unittest discover -s b200/tests"""
import glob, json, os, sys, unittest
sys.path.insert(0, "b200/analysis")
from curves import ratio_ci
from tuned import verdict
rows = lambda p: [json.loads(l) for l in open(p).read().splitlines() if l.strip()]
CONF = [p for p in glob.glob("b200/runs/*-p[26]/confirm-*.jsonl")]
class T(unittest.TestCase):
    def test_paired_statistics(self):
        d = {s: {b: 1 + .1 * b + .3 * s for b in range(10)} for s in range(3)}; n = {s: {b: 1.04 * v for b, v in x.items()} for s, x in d.items()}
        for v in ratio_ci(n, d): self.assertAlmostEqual(v, .04, places=9)      # shared drift must cancel in the interval
    def test_threshold_is_unrounded(self):
        self.assertEqual([verdict((.05, .05, h)) for h in (.05, .0500001)], ["pass", "inconclusive"]); self.assertEqual(verdict((.06, .0500001, .07)), "fail")
    def test_sm_proof_and_token_counts(self):
        self.assertTrue(CONF)
        for p in CONF:
            for r in rows(p):
                if r["kind"] == "variant":
                    for x in r["nodes"]: self.assertEqual((x["kernel_nodes"], x["other"]), (x["in_expected_ctx"], {}), p)
                if r["kind"] == "trial":
                    self.assertGreaterEqual(r["replays"], r["steps"], p); self.assertEqual(r["gpu_batches"], r["steps"] + 6, p); self.assertEqual(r["sms"], int(r["variant"][1:]), p)
    def test_ncu_denied_fallback_recorded(self):
        c = {x["id"]: x for x in json.load(open("b200/manifest.json"))["cases"]}["p0-ncu"]; self.assertEqual(c["status"], "blocked"); self.assertIn("ERR_NVGPUCTRPERM", open(c["evidence"]).read())
    def test_p4_isolation(self):
        for p in glob.glob("b200/runs/*-p4/sens-*.jsonl"):
            R = rows(p); self.assertTrue(all(r["disjoint"] for r in R if r["kind"] == "proof")); self.assertTrue(all(r["tokens_match"] for r in R if r["kind"] == "trial"), p)
    def test_energy_gate(self):
        for p in glob.glob("b200/runs/*-p7/energy-*.jsonl"):
            for r in rows(p):
                want = r.get("updates", 0) >= 6 and r["counter_J"] > 0 and r["rel_diff"] <= .1 and r["cadence_s"] <= .05 and r["span_s"] >= 4.5
                self.assertEqual(bool(r["gate_ok"]), bool(want), p); self.assertEqual(r["primary_J_per_token"] is None, not want)
    def test_manifest_evidence_exists(self):
        for c in json.load(open("b200/manifest.json"))["cases"]:
            self.assertIn(c["status"], {"planned", "running", "complete", "failed", "blocked", "skipped-budget"})
            if c["status"] in ("complete", "failed"):
                for e in [c["evidence"]] if isinstance(c["evidence"], str) else c["evidence"]: self.assertTrue(os.path.exists(e), e)
if __name__ == "__main__": unittest.main()
