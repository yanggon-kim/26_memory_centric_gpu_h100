"""Correctness of tuned variants: logits on identical prefixes, up to and including each request's first divergent token."""
import argparse, json
import tuned; tuned.install()
from engine import Bench, Variant
from run_tuned import materialize
import torch
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--B", type=int, required=True); p.add_argument("--lock", required=True); p.add_argument("--out", required=True); a = p.parse_args()
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, capture_sizes=[a.B], mem=0.75); ws = tuned.model_weights(b); lock = json.load(open(a.lock)); f = open(a.out, "x")
    rec = []; ms = b.runner.model_state; o = ms.compute_sample_logits
    def hook(*x, **k):
        r = o(*x, **k); rec.append(r.float().cpu()); return r
    ms.compute_sample_logits = hook
    b.add(Variant("S148", None)); b.add(Variant("S72", 72)); names = ["S148", "S72"]
    for s, l in lock.items():
        d = materialize(l["proj"], a.model, a.B); tuned.prepare(ws, [d], a.B)
        b.add(Variant(f"T{s}", None if s == "148" else int(s), patch=lambda d=d, l=l: tuned.use(b, d, sm_target=l["attn"][1]))); names.append(f"T{s}")
    for L in (4096, 1024):
        for corpus in ("bridge", "heldout"):
            ref = None
            for n in names:
                b.activate(n); b.trial(a.B, L, settle=0, corpus=corpus); rec.clear(); t = b.trial(a.B, L, settle=0, corpus=corpus)["tokens"]; lg = [x for x in rec if x.shape[0] == a.B][:len(t[0])]
                if ref is None: ref = (t, lg); continue
                worst = 0.0; div = []; ok = all(bool(torch.isfinite(x).all()) for x in lg)
                for j in range(a.B):
                    for i, (x, y) in enumerate(zip(ref[1], lg)):
                        worst = max(worst, (x[j] - y[j]).abs().max().item())
                        if t[j][i] != ref[0][j][i]:
                            top = x[j].topk(2).values; div.append(dict(req=j, step=i, ref_top2_gap=(top[0] - top[1]).item())); break
                r = dict(kind="logits", model=a.model, B=a.B, L=L, corpus=corpus, variant=n, max_abs_diff=worst, finite=ok, divergences=div, passed=ok and worst <= 0.5 and all(d["ref_top2_gap"] <= 0.25 for d in div))
                f.write(json.dumps(r) + "\n"); f.flush(); print("LOGITS", json.dumps(r), flush=True)
