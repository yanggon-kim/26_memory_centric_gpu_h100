"""P0 diagnostic: %smid markers inside graph entry, each attention layer, graph exit and around eager sampling,
plus a CUPTI trace of every kernel's stream over checked decode steps. No headline timings."""
import collections, ctypes, json, sys, torch
from engine import Bench, Variant
from vllm.v1.attention.backends import flashinfer as fi

lib = ctypes.CDLL("build/libsmid_marker.so"); lib.smid_mark.argtypes = [ctypes.c_void_p] * 2
bufs = {}; enabled = [False]

def mark(where):
    if enabled[0]:
        s = torch.cuda.current_stream().cuda_stream
        assert lib.smid_mark(s, bufs[where].data_ptr()) == 0

def ids(t):
    return [32 * k + j for k, w in enumerate(t.tolist()) for j in range(32) if (w >> j) & 1]

if __name__ == "__main__":
    out = sys.argv[1]
    b = Bench("Qwen/Qwen2.5-1.5B-Instruct")
    for k in ("graph_entry", "attention_interior", "graph_exit", "eager_sampling"):
        bufs[k] = torch.zeros(32, dtype=torch.int32, device="cuda")
    of = fi.FlashInferImpl.forward
    def fwd(self, *a, **k):
        r = of(self, *a, **k); mark("attention_interior"); return r
    fi.FlashInferImpl.forward = fwd
    b.runner.model.register_forward_pre_hook(lambda *a: mark("graph_entry"))
    b.runner.model.register_forward_hook(lambda *a: mark("graph_exit"))
    osample = b.runner.sample
    def sample(*a, **k):
        r = osample(*a, **k); mark("eager_sampling"); return r
    b.runner.sample = sample
    f = open(out, "w")
    for sms in (None, 148, 112, 72, 8):
        n = "native" if sms is None else f"sm{sms}"
        # clean graphs for tracing
        enabled[0] = False; b.add(Variant(n, sms)); b.trial(8, 1024)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            r = b.trial(8, 1024)
        ks = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        p.export_chrome_trace(f"build/trace_{n}.json")
        tr = [e for e in json.load(open(f"build/trace_{n}.json"))["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        by = collections.Counter((e["cat"], e["args"].get("stream"), e["args"].get("context")) for e in tr)
        # marked graphs
        enabled[0] = True; b.add(Variant(n + "-marked", sms)); 
        for t in bufs.values(): t.zero_()
        r2 = b.trial(8, 1024); torch.cuda.synchronize()
        obs = {k: ids(v.cpu()) for k, v in bufs.items()}
        rec = dict(variant=n, granted=b.variants[n].granted, observed_counts={k: len(v) for k, v in obs.items()}, ids=obs,
                   replays=r2["replays"], tokens_match=r2["tokens"] == r["tokens"],
                   trace=[dict(kind=k[0], stream=k[1], context=k[2], n=c) for k, c in by.items()])
        f.write(json.dumps(rec) + "\n"); f.flush()
        print("SMID", json.dumps({k: v for k, v in rec.items() if k != "ids"}))
