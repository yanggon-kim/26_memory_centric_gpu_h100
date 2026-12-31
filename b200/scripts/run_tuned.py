"""P2: whole-decoder S(F), S(s), T(F), X(s), T(s).
lock:    choose projections from isolated graph-replay screens, then attention inside the decoder; write choices.
confirm: fresh engine starts, randomized paired blocks, choices read from the lock file only."""
import argparse, glob, json, os, random, subprocess, time
import tuned; tuned.install()
from engine import Bench, Variant, SEED
from proj_screen import SHAPES
from run_curve import telemetry
import pynvml, torch

def load_proj(screen, model, B, s):
    """Best screened candidate per projection at SM count s. Same pool and repetitions at every count."""
    best = {}
    for l in open(screen):
        r = json.loads(l)
        if r["kind"] == "time" and r["sms"] == s and r["cand"][0] != "torch":
            if r["proj"] not in best or r["us"] < best[r["proj"]][0]: best[r["proj"]] = (r["us"], r["cand"])
    return {k: v[1] for k, v in best.items()}

def materialize(choice, model, B):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import SkinnyGemmConfig
    import re
    d = {}
    for p, (fam, n) in choice.items():
        i, o, _ = SHAPES[model][p]
        if fam == "lt": d[i, o] = ("lt", n, B)
        elif fam == "frag": S, U = map(int, re.match(r"S(\d+)U(\d+)", n).groups()); d[i, o] = ("frag", S, U, B)
        else:
            b, q, v, u = map(int, re.match(r"b(\d+)o(\d+)v(\d+)u(\d+)", n).groups())
            d[i, o] = ("skinny", SkinnyGemmConfig(B, b, q, k_unroll=u, vector_width=v, static_k=i), B)
    return d

# "cake" was screened in lock_attempt1 (~230 ms per step at every count, cause not isolated) and removed.
ATTN = [("trtllm-gen", t) for t in (40, 56, 72, 88, 112, 148, 222)]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("stage"); p.add_argument("--model", required=True); p.add_argument("--B", type=int, required=True)
    p.add_argument("--sms", default="148,112,96,88,72,56"); p.add_argument("--L", default="4096"); p.add_argument("--screen"); p.add_argument("--lock", required=True)
    p.add_argument("--start", type=int, default=0); p.add_argument("--blocks", type=int, default=10); p.add_argument("--out", required=True)
    p.add_argument("--corpus", default="bridge"); p.add_argument("--steps", type=int, default=20); p.add_argument("--max-len", type=int, default=8192); p.add_argument("--mem", type=float, default=0.8); p.add_argument("--mnbt", type=int, default=0); p.add_argument("--attn", default="", help="lock: attention sm_targets to try, replacing ATTN; same list at every SM count"); p.add_argument("--base-attn", default="", help="confirm: also measure E148, the full GPU with the same projections and this TRTLLM attention sm_target"); p.add_argument("--proj-lock", default="", help="lock: take projections from this lock file instead of the screen")
    a = p.parse_args(); sms = [int(s) for s in a.sms.split(",")]; Ls = [int(x) for x in a.L.split(",")]
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0); probe = lambda: telemetry(h)
    a.mnbt = a.mnbt or (need if (need := a.B * max(map(int, str(a.L).split(',')))) > 32768 else 0)   # whole batch in one prefill step
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, max_len=a.max_len, capture_sizes=[a.B], mem=a.mem, **(dict(max_num_batched_tokens=a.mnbt) if a.mnbt else {}))
    ws = tuned.model_weights(b); f = open(a.out, "x")
    def w(d): f.write(json.dumps(d) + "\n"); f.flush()
    w(dict(kind="header", model=a.model, args=vars(a), async_scheduling=b.async_scheduling, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), utc=time.strftime("%FT%TZ", time.gmtime())))
    def cfgvar(name, s, proj, attn):
        d = materialize(proj, a.model, a.B); tuned.prepare(ws, [d], a.B); tuned.ACTIVE["count"] = {}
        v = b.add(Variant(name, s, patch=lambda: tuned.use(b, d, sm_target=attn[1], paged_backend=attn[0]), config=dict(proj=proj, attn=attn)))
        w(dict(kind="variant", name=name, granted=v.granted, config=v.config, nodes=v.nodes, launches={str(k): n for k, n in tuned.ACTIVE["count"].items()}))
        return v
    def blocks(names, L, n, warm=3):
        for x in names:
            b.activate(x)
            for _ in range(warm): b.trial(a.B, L, steps=a.steps, corpus=a.corpus, settle=0)
        rng = random.Random(SEED + a.start + L); ref = None; res = {x: [] for x in names}
        for blk in range(n):
            o = names[:]; rng.shuffle(o)
            for pos, x in enumerate(o):
                b.activate(x); r = b.trial(a.B, L, steps=a.steps, corpus=a.corpus, probe=probe); t = r.pop("tokens")
                if x == "S148": 
                    if ref is None: ref = t; w(dict(kind="reference", L=L, tokens=t))
                r["agree"] = None if ref is None else sum(p == q for i, j in zip(t, ref) for p, q in zip(i, j)) / (len(ref) * len(ref[0]))
                r["clean"] = r["post"]["sm_mhz"] >= 1950 and not r["post"]["throttle"] & ~1
                if r["clean"]: res[x].append(r["wall_ms"])
                w(dict(kind="trial", start=a.start, block=blk, pos=pos, **r))
        return {k: sorted(v)[len(v) // 2] if v else float("nan") for k, v in res.items()}
    b.add(Variant("S148", None))
    if a.stage == "lock":
        lock = {}
        for s in sms:
            proj = json.load(open(a.proj_lock))[str(s)]["proj"] if a.proj_lock else load_proj(a.screen, a.model, a.B, s); names = []
            for be, t in [(x, a.B) if x.startswith("gqa:") else ("trtllm-gen", int(x)) for x in a.attn.split(",")] if a.attn else ATTN:
                n = f"A{s}-{be}-{t}"
                try: cfgvar(n, s, proj, (be, t)); names.append(n)
                except Exception as e: w(dict(kind="error", name=n, error=repr(e)[:400])); print("ERR", n, repr(e)[:200])
            m = blocks(names, Ls[0], a.blocks); best = min(m, key=m.get); lock[str(s)] = dict(proj=proj, attn=b.variants[best].config["attn"], ms=m[best])
            print("LOCK", a.model, a.B, s, {k: round(v, 4) for k, v in m.items()}, flush=True)
            for n in names: b.variants.pop(n).graphs.clear()
            b.activate("S148"); torch.cuda.empty_cache()
        json.dump(lock, open(a.lock, "w"), indent=1)
    else:
        lock = json.load(open(a.lock)); names = ["S148"]; F = lock["148"]
        cfgvar("T148", 148, F["proj"], F["attn"]); names.append("T148")
        if a.base_attn: cfgvar("E148", 148, F["proj"], ("trtllm-gen", int(a.base_attn))); names.append("E148")
        for s in sms:
            if s == 148: continue
            b.add(Variant(f"S{s}", s)); cfgvar(f"X{s}", s, F["proj"], F["attn"]); cfgvar(f"T{s}", s, lock[str(s)]["proj"], lock[str(s)]["attn"]); names += [f"S{s}", f"X{s}", f"T{s}"]
        for L in Ls: print("CONFIRM", a.model, a.B, L, {k: round(v, 4) for k, v in blocks(names, L, a.blocks).items()}, flush=True)
    print("DONE")
