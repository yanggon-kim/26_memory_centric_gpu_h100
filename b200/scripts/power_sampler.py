"""Board power/energy sampler in its own process, so the decode loop's GIL cannot stall it. perf_counter is CLOCK_MONOTONIC, shared across processes."""
import sys, time
import pynvml
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0); f = open(sys.argv[1], "w", buffering=1)
while True:
    t0 = time.perf_counter(); e = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); p = pynvml.nvmlDeviceGetFieldValues(h, [(pynvml.NVML_FI_DEV_POWER_INSTANT, 0)])[0].value.uiVal / 1e3; t1 = time.perf_counter()
    c = pynvml.nvmlDeviceGetClockInfo(h, 1); r = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
    f.write(f"{(t0 + t1) / 2!r} {p} {e} {c} {r} {t1 - t0!r}\n"); time.sleep(max(0, 0.02 - (time.perf_counter() - t0)))
