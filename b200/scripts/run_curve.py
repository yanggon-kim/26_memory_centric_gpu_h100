"""Randomized paired blocks of pure-decode trials over SM allocations. One process = one engine start."""
import argparse, json, os, random, subprocess, time
from engine import Bench, Variant, SEED
import pynvml

def telemetry(h):
    n = pynvml
    return dict(sm_mhz=n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM), mem_mhz=n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM),
                temp=n.nvmlDeviceGetTemperature(h, 0), power_w=n.nvmlDeviceGetPowerUsage(h) / 1e3,
                throttle=n.nvmlDeviceGetCurrentClocksEventReasons(h), procs=len(n.nvmlDeviceGetComputeRunningProcesses(h)))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--shapes", default="8x4096,1x4096")
    p.add_argument("--sms", default="148,112,72"); p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--warm", type=int, default=3); p.add_argument("--start", type=int, default=0)
    p.add_argument("--steps", type=int, default=20); p.add_argument("--sync", action="store_true")
    p.add_argument("--max-len", type=int, default=8192); p.add_argument("--corpus", default="bridge")
    p.add_argument("--settle", type=float, default=0.3); p.add_argument("--out", required=True)
    a = p.parse_args()
    shapes = [tuple(map(int, s.split("x"))) for s in a.shapes.split(",")]
    sizes = sorted({b for b, _ in shapes})
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    b = Bench(a.model, max_batch=max(sizes), max_len=a.max_len, capture_sizes=sizes, async_scheduling=False if a.sync else None)
    names = ["native"]; b.add(Variant("native"))
    for s in map(int, a.sms.split(",")):
        b.add(Variant(f"sm{s}", s)); names.append(f"sm{s}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    f = open(a.out, "x")
    def w(d): f.write(json.dumps(d) + "\n"); f.flush()
    w(dict(kind="header", model=a.model, args=vars(a), async_scheduling=b.async_scheduling, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           engine={k: v for k, v in b.args.items()}, nodes={n: b.variants[n].nodes for n in names}, granted={n: b.variants[n].granted for n in names}))
    rng = random.Random(SEED + a.start); refs = {}
    for B, L in shapes:
        for n in names:
            b.activate(n)
            for _ in range(a.warm): b.trial(B, L, steps=a.steps, corpus=a.corpus, settle=0)
        for blk in range(a.blocks):
            order = names[:]; rng.shuffle(order)
            for pos, n in enumerate(order):
                b.activate(n)
                try:
                    r = b.trial(B, L, steps=a.steps, corpus=a.corpus, settle=a.settle, probe=lambda: telemetry(h))
                except RuntimeError as e:
                    w(dict(kind="failed", B=B, L=L, variant=n, block=blk, error=str(e))); raise
                t = r.pop("tokens")
                if (B, L) not in refs and n == "native":
                    refs[B, L] = t; w(dict(kind="reference", B=B, L=L, tokens=t))
                w(dict(kind="trial", start=a.start, block=blk, pos=pos, clean=r["post"]["sm_mhz"] >= 1950 and not r["post"]["throttle"] & ~1, **r))
    print("DONE", a.out)
