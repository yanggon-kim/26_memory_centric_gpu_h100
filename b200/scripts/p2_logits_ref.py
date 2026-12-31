"""Control for the logits check: distance of stock and tuned decode logits from FP32 GEMMs rounded to BF16, on identical prefixes."""
import argparse, json
import tuned; tuned.install()
from engine import Bench, Variant
from run_tuned import materialize
import torch
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--B", type=int, required=True); p.add_argument("--lock", required=True); p.add_argument("--out", required=True); a = p.parse_args()
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, capture_sizes=[a.B], mem=0.6, **(dict(max_num_batched_tokens=a.B * 4096) if a.B > 8 else {})); ws = tuned.model_weights(b); lock = json.load(open(a.lock)); f = open(a.out, "x")
    rec = []; ms = b.runner.model_state; o = ms.compute_sample_logits
    def hook(*x, **k):
        r = o(*x, **k); rec.append(r.float().cpu()); return r
    ms.compute_sample_logits = hook
    fp = {(W.shape[1], W.shape[0]): ("fp32", a.B) for W, _ in ws}
    b.add(Variant("R148", None, patch=lambda: tuned.use(b, fp))); b.add(Variant("S148", None)); names = ["R148", "S148"]
    assert sum(n for (k, c), n in tuned.ACTIVE["count"].items() if c == "fp32") > 0, "FP32 reference was never used"
    for s, l in lock.items():
        d = materialize(l["proj"], a.model, a.B); tuned.prepare(ws, [d], a.B)
        b.add(Variant(f"T{s}", None if s == "148" else int(s), patch=lambda d=d, l=l: tuned.use(b, d, sm_target=l["attn"][1], paged_backend=l["attn"][0]))); names.append(f"T{s}")
    for L in (4096, 1024):
        for corpus in ("bridge", "heldout"):
            ref = None
            for n in names:
                b.activate(n); b.trial(a.B, L, settle=0, corpus=corpus); rec.clear(); t = b.trial(a.B, L, settle=0, corpus=corpus)["tokens"]; lg = [x for x in rec if x.shape[0] == a.B][:len(t[0])]
                if ref is None: ref = (t, lg); continue
                sq = cnt = 0; worst = 0.0; div = []; steps = 0
                for j in range(a.B):
                    for i, (x, y) in enumerate(zip(ref[1], lg)):
                        e = x[j] - y[j]; sq += e.pow(2).sum().item(); cnt += e.numel(); worst = max(worst, e.abs().max().item()); steps += 1
                        if t[j][i] != ref[0][j][i]:
                            top = x[j].topk(2).values; div.append(dict(req=j, step=i, ref_top2_gap=(top[0] - top[1]).item())); break
                r = dict(kind="logits_ref", model=a.model, B=a.B, L=L, corpus=corpus, variant=n, rms=(sq / cnt) ** .5, max_abs_diff=worst, positions=steps, divergences=div)
                f.write(json.dumps(r) + "\n"); f.flush(); print("REF", json.dumps(r), flush=True)
