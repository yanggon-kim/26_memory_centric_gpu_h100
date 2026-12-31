"""P7: gross board energy over long pure-decode windows, full vs reduced, stock vs tuned. Also the sustained steady-state timing."""
import argparse, json, random, threading, time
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
        d = materialize(l["proj"], a.model, a.B); tuned.prepare(ws, [d], a.B); b.add(Variant(n, s, patch=lambda: tuned.use(b, d, sm_target=l["attn"][1])))
    b.add(Variant("S148", None)); cfg("T148", 148, lock["148"]); names = ["S148", "T148"]
    for s in map(int, a.sms.split(",")): b.add(Variant(f"S{s}", s)); cfg(f"T{s}", s, lock[str(s)]); names += [f"S{s}", f"T{s}"]
    for n in names: b.activate(n); b.trial(a.B, a.L, settle=0)
    rng = random.Random(SEED)
    for win in range(a.windows):
        o = names[:]; rng.shuffle(o)
        for n in o:
            b.activate(n); S = []; run = [True]; mark = {}
            E = lambda: (time.perf_counter(), pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
            def sampler():
                while run[0]:
                    S.append((time.perf_counter(), pynvml.nvmlDeviceGetFieldValues(h, [(pynvml.NVML_FI_DEV_POWER_INSTANT, 0)])[0].value.uiVal / 1e3, pynvml.nvmlDeviceGetTotalEnergyConsumption(h), pynvml.nvmlDeviceGetClockInfo(h, 1), pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))); time.sleep(0.02)
            th = threading.Thread(target=sampler, daemon=True); th.start()
            r = b.trial(a.B, a.L, steps=a.steps, probe=lambda: (mark.__setitem__("a" if "a" not in mark else "b", E()), telemetry(h))[1], events=False)
            run[0] = False; th.join(); r.pop("tokens"); (t0, _), (t1, _) = mark["a"], mark["b"]
            ins = [s for s in S if t0 <= s[0] <= t1]; en = [s[2] for s in ins]; upd = [i for i in range(1, len(en)) if en[i] != en[i - 1]]
            # Energy between first and last counter updates inside the window; power integrated over exactly the same span.
            ok = False; res = {}
            if len(upd) >= 6:
                i, j = upd[0], upd[-1]; dt = ins[j][0] - ins[i][0]; ec = (en[j] - en[i]) / 1e3
                ep = sum((ins[k + 1][0] - ins[k][0]) * (ins[k + 1][1] + ins[k][1]) / 2 for k in range(i, j)); cad = dt / (j - i)
                tok = a.B * dt / (r["wall_ms"] / 1e3); rel = abs(ec - ep) / ec; ok = ec > 0 and rel <= .10 and cad <= .05 and dt >= 4.5
                res = dict(span_s=dt, counter_J=ec, sampled_J=ep, rel_diff=rel, cadence_s=cad, updates=len(upd), J_per_token_counter=ec / tok, J_per_token_sampled=ep / tok, mean_W=ec / dt,
                           mean_sm_mhz=sum(s[3] for s in ins) / len(ins), throttled_frac=sum(bool(s[4] & ~1) for s in ins) / len(ins))
            w(dict(kind="energy", model=a.model, window=win, gate_ok=ok, primary_J_per_token=res.get("J_per_token_counter") if ok else None, **res, **r))
            print("ENERGY", n, f"{r['wall_ms']:.4f}ms", {k: round(v, 4) for k, v in res.items()}, "ok" if ok else "NA", flush=True)
