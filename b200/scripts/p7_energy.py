"""P7: gross board energy over long pure-decode windows, full vs reduced, stock vs tuned. Also the sustained steady-state timing."""
import argparse, atexit, gzip, json, os, random, subprocess, sys, tempfile, time
import tuned; tuned.install()
from engine import Bench, Variant, SEED
from run_tuned import materialize
from run_curve import telemetry
import pynvml, torch
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--B", type=int, required=True); p.add_argument("--L", type=int, default=1024); p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--sms", default="112,96,72"); p.add_argument("--windows", type=int, default=3); p.add_argument("--lock", required=True); p.add_argument("--out", required=True); a = p.parse_args()
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, capture_sizes=[a.B], mem=0.75); ws = tuned.model_weights(b); lock = json.load(open(a.lock)); f = open(a.out, "x")
    w = lambda r: (f.write(json.dumps(r) + "\n"), f.flush())
    def cfg(n, s, l):
        d = materialize(l["proj"], a.model, a.B); tuned.prepare(ws, [d], a.B); b.add(Variant(n, s, patch=lambda: tuned.use(b, d, sm_target=l["attn"][1], paged_backend=l["attn"][0])))
    b.add(Variant("S148", None)); cfg("T148", 148, lock["148"]); names = ["S148", "T148"]
    for s in map(int, a.sms.split(",")): b.add(Variant(f"S{s}", s)); cfg(f"T{s}", s, lock[str(s)]); names += [f"S{s}", f"T{s}"]
    for n in names: b.activate(n); b.trial(a.B, a.L, settle=0)
    log = tempfile.mktemp(); sp = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "power_sampler.py"), log]); atexit.register(sp.kill); time.sleep(1.5)
    pos = 0
    rng = random.Random(SEED)
    good = dict.fromkeys(names, 0); raw = gzip.open(a.out + ".samples.gz", "xt")
    # Repeat until every variant has a.windows valid windows (at most 3x). Acceptance looks only at sensor timing and the fixed gate.
    for win in range(3 * a.windows):
        o = [n for n in names if good[n] < a.windows]; rng.shuffle(o)
        for n in o:
            b.activate(n); mark = {}
            def probe():      # NVML reads can block for seconds: the window opens after the first and closes before the second
                if "a" not in mark: t = telemetry(h); mark["a"] = time.perf_counter(); return t
                mark["b"] = time.perf_counter(); return telemetry(h)
            r = b.trial(a.B, a.L, steps=a.steps, probe=probe, events=False)
            assert sp.poll() is None, 'sampler died'; time.sleep(.1)
            with open(log) as g: g.seek(pos); txt = g.read(); txt = txt[:txt.rfind('\n') + 1]; pos += len(txt)
            S = [(float(x[0]), float(x[1]), int(x[2]), int(x[3]), int(x[4]), float(x[5])) for x in map(str.split, txt.splitlines())]
            r.pop("tokens"); t0, t1 = mark["a"] + .1, mark["b"] - .1
            raw.write(json.dumps(dict(variant=n, window=win, t0=t0, t1=t1, samples=[s for s in S if t0 - 1 <= s[0] <= t1 + 1])) + "\n"); raw.flush()
            inw = [s for s in S if t0 <= s[0] <= t1]; stalled = sum(s[5] > .05 for s in inw); segs = [[]]
            for s in inw:         # longest stretch without a stalled read (>50 ms) or a sampling gap (>100 ms)
                if s[5] > .05: segs.append([]); continue
                if segs[-1] and s[0] - segs[-1][-1][0] > .1: segs.append([])
                segs[-1].append(s)
            ins = max(segs, key=lambda g: g[-1][0] - g[0][0] if g else 0); en = [s[2] for s in ins]; upd = [i for i in range(1, len(en)) if en[i] != en[i - 1]]
            # Energy between first and last counter updates inside the window; power integrated over exactly the same span.
            ok = False; res = {}
            if len(upd) >= 6:
                i, j = upd[0], upd[-1]; dt = ins[j][0] - ins[i][0]; ec = (en[j] - en[i]) / 1e3
                ep = sum((ins[k + 1][0] - ins[k][0]) * (ins[k + 1][1] + ins[k][1]) / 2 for k in range(i, j)); cad = dt / (j - i)
                tok = a.B * dt / (r["wall_ms"] / 1e3); rel = abs(ec - ep) / ec; ok = ec > 0 and rel <= .10 and cad <= .05 and dt >= 4.5
                gap = max(ins[k + 1][0] - ins[k][0] for k in range(i, j))
                res = dict(span_s=dt, window_s=t1 - t0, max_gap_s=gap, max_read_s=max(s[5] for s in ins), counter_J=ec, sampled_J=ep, rel_diff=rel, cadence_s=cad, updates=len(upd), J_per_token_counter=ec / tok, J_per_token_sampled=ep / tok, mean_W=ec / dt,
                           mean_sm_mhz=sum(s[3] for s in ins) / len(ins), throttled_frac=sum(bool(s[4] & ~1) for s in ins) / len(ins))
            good[n] += ok
            w(dict(kind="energy", stalled_reads=stalled, segments=sum(bool(g) for g in segs), model=a.model, window=win, gate_ok=ok, primary_J_per_token=res.get("J_per_token_counter") if ok else None, **res, **r))
            print("ENERGY", n, f"{r['wall_ms']:.4f}ms", {k: round(v, 4) for k, v in res.items()}, "ok" if ok else f"NA stalled={stalled}", flush=True)
