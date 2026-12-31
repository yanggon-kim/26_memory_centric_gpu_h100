"""P4: victim SMs fixed, disjoint helper load. Measures whole-step time, victim streaming ceiling and scalar ceiling per level."""
import argparse, ctypes, faulthandler, json, random, time
import tuned; tuned.install()
from engine import Bench, Variant, SEED
from run_tuned import materialize
from run_curve import telemetry
import pynvml, torch
lib = ctypes.CDLL("build/libhelper.so")
lib.helper_error.restype = ctypes.c_char_p; lib.helper_stop.restype = ctypes.c_longlong; lib.victim_ceiling.restype = ctypes.c_double
lib.helper_start.argtypes = [ctypes.c_int, ctypes.c_uint]
# label -> (mode, delay cycles between 16 KiB chunks)
LEVELS = {"idle": None, "hbm_low": (0, 6000), "hbm_mid": (0, 2500), "hbm_high": (0, 1200), "hbm_max": (0, 0), "compute": (1, 0), "l2": (2, 2500)}
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="7B"); p.add_argument("--B", type=int, default=8); p.add_argument("--L", type=int, default=4096)
    p.add_argument("--victim", type=int, default=96); p.add_argument("--lock", required=True); p.add_argument("--blocks", type=int, default=10); p.add_argument("--start", type=int, default=0); p.add_argument("--out", required=True); a = p.parse_args()
    faulthandler.dump_traceback_later(150, repeat=True)   # shows where a stall happens
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=a.B, capture_sizes=[a.B], mem=0.75)
    st, cx, gr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
    hs = lib.helper_init(a.victim, ctypes.byref(st), ctypes.byref(cx), ctypes.byref(gr)); assert hs > 0, lib.helper_error()
    lock = json.load(open(a.lock))[str(a.victim)]; d = materialize(lock["proj"], a.model, a.B); tuned.prepare(tuned.model_weights(b), [d], a.B)
    # Route the variant onto the victim stream of the shared split.
    class Ctx: _context = cx.value
    Ctx.Stream = staticmethod(lambda: torch.cuda.ExternalStream(st.value, 0))
    real = torch.cuda.GreenContext; torch.cuda.GreenContext = lambda num_sms: Ctx
    b.add(Variant("T", a.victim, patch=lambda: tuned.use(b, d, sm_target=lock["attn"][1]))); torch.cuda.GreenContext = real
    f = open(a.out, "x"); w = lambda r: (f.write(json.dumps(r) + "\n"), f.flush())
    b.activate("T")
    for _ in range(4): b.trial(a.B, a.L, settle=0)
    w(dict(kind="header", args=vars(a), victim=gr.value, helper=hs, nodes=b.variants["T"].nodes))
    torch.cuda.synchronize = lambda *x, **k: b.active.stream.synchronize()   # a device-wide wait would block on the helper
    # Lazy loading of a kernel needs a context-wide wait, which never ends while the helper spins: load everything first.
    lib.victim_ceiling(0); lib.victim_ceiling(1); telemetry(h)
    for m, dl in filter(None, LEVELS.values()):
        assert lib.helper_start(m, dl) == 0, lib.helper_error()
        time.sleep(.05); lib.helper_stop()
    print("WARM ok", flush=True)
    rng = random.Random(SEED + a.start); ref = None
    for blk in range(a.blocks):
        o = list(LEVELS); rng.shuffle(o)
        for lv in o:
            L = LEVELS[lv]
            state = {}
            def begin():
                if L: assert lib.helper_start(*L) == 0, lib.helper_error()
                state["t0"] = time.perf_counter(); return telemetry(h)
            def end():
                r = telemetry(h); state["bw"] = lib.victim_ceiling(0); state["fma"] = lib.victim_ceiling(1)
                if L: state["moved"] = lib.helper_stop()
                state["t1"] = time.perf_counter(); return r
            r = b.trial(a.B, a.L, steps=60, probe=begin, post=end)
            t = r.pop("tokens"); ref = ref or t
            w(dict(kind="trial", start=a.start, block=blk, level=lv, ceiling_TBps=state["bw"], fma_TFLOPs=state["fma"],
                   helper_TBps=state.get("moved", 0) / (state["t1"] - state["t0"]) / 1e12, tokens_match=t == ref, **r))
            print("P4", blk, lv, flush=True)
    ids = (ctypes.c_uint * 64)(); lib.helper_ids(ids); S = lambda o: [32 * k + j for k in range(32) for j in range(32) if ids[o + k] >> j & 1]
    hi, vi = S(0), S(32); w(dict(kind="proof", helper_ids=hi, victim_ids=vi, disjoint=not set(hi) & set(vi))); print("PROOF", len(hi), len(vi), not set(hi) & set(vi))
