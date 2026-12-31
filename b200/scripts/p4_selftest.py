"""Gate for P4: helper and victim must run side by side. Launch latency and the compute ceiling must stay near idle under every load."""
import ctypes, faulthandler, json, sys, time
import torch
faulthandler.dump_traceback_later(60, exit=True)
lib = ctypes.CDLL("build/libhelper.so"); lib.helper_error.restype = ctypes.c_char_p; lib.helper_stop.restype = ctypes.c_longlong; lib.victim_ceiling.restype = ctypes.c_double
lib.helper_start.argtypes = [ctypes.c_int, ctypes.c_uint]
torch.zeros(1, device="cuda"); st, cx, gr = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_int()
hs = lib.helper_init(int(sys.argv[1]), ctypes.byref(st), ctypes.byref(cx), ctypes.byref(gr)); assert hs > 0, lib.helper_error()
s = torch.cuda.ExternalStream(st.value, 0); x = torch.ones(1024, device="cuda"); lib.victim_ceiling(0); lib.victim_ceiling(1)
def launch_us():      # mean of 200 tiny back-to-back kernels on the victim stream
    with torch.cuda.stream(s):
        for _ in range(20): x.add_(0)
        s.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record()
        for _ in range(200): x.add_(0)
        b.record(); b.synchronize(); return a.elapsed_time(b) * 1e3 / 200
launch_us(); base = None
for name, lv in {"idle": None, "hbm_low": (0, 6000), "hbm_mid": (0, 2500), "hbm_high": (0, 1200), "hbm_max": (0, 0), "compute": (1, 0), "l2": (2, 2500)}.items():
    solo = 0.0
    if lv:
        assert lib.helper_start(*lv) == 0; t = time.perf_counter(); time.sleep(.3); m = lib.helper_stop(); solo = m / (time.perf_counter() - t) / 1e12
        assert lib.helper_start(*lv) == 0; time.sleep(.05)
    t = time.perf_counter(); u = launch_us(); fma = lib.victim_ceiling(1); bw = lib.victim_ceiling(0)
    if lv: lib.helper_stop()
    base = base or (u, fma); r = dict(level=name, victim=gr.value, helper=hs, helper_solo_TBps=round(solo, 3), launch_us=round(u, 2), fma_TFLOPs=round(fma, 1), hbm_TBps=round(bw, 2), concurrent=u < 1.5 * base[0] and fma > .95 * base[1])
    print(json.dumps(r), flush=True)
