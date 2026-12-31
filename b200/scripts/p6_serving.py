"""P6: prefill cost vs SM count and chunk budget; open-loop mixed serving with stock kernels at verified SM counts."""
import argparse, json, random, time
import numpy as np
from engine import Bench, Variant, SEED
import torch
from vllm import SamplingParams
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="7B"); p.add_argument("--sms", default="96,72"); p.add_argument("--out", required=True); p.add_argument("--secs", type=float, default=20); p.add_argument("--order", type=int, default=0, help="rotate variant order; >0 also skips part A"); p.add_argument("--caps", default="", help="fixed native capacities req/s, one per workload"); a = p.parse_args()
    b = Bench(f"Qwen/Qwen2.5-{a.model}-Instruct", max_batch=64, max_len=20480, capture_sizes=[1, 2, 4, 8, 16, 24, 32, 48, 64], mem=0.85)
    f = open(a.out, "x"); w = lambda r: (f.write(json.dumps(r) + "\n"), f.flush()); names = ["native"]; b.add(Variant("native"))
    for s in a.sms.split(","): b.add(Variant(f"sm{s}", int(s))); names.append(f"sm{s}")
    sched = b.core.scheduler; attr = "max_num_scheduled_tokens"; assert hasattr(sched, attr); full = getattr(sched, attr)
    its = []; ex = b.runner.execute_model
    def execute_model(so, *x, **k):
        n = so.num_scheduled_tokens
        if n: its.append([len(n), sum(n.values()), sum(1 for v in n.values() if v == 1), torch.cuda.Event(enable_timing=True)]); its[-1][3].record(b.active.stream)
        return ex(so, *x, **k)
    b.runner.execute_model = execute_model
    rng = np.random.default_rng(SEED); uid = [0]
    def add(L, out):
        uid[0] += 1; r = f"s{uid[0]}"
        b.eng.add_request(r, {"prompt_token_ids": rng.integers(0, 100000, L).tolist()}, SamplingParams(temperature=0, max_tokens=out, ignore_eos=True, detokenize=False)); return r
    # A. isolated prefill, whole vs chunked
    for L in () if a.order else (1024, 4096, 16384):
        for bud in (full, 2048, 1024, 512, 256):
            if bud < full and bud >= L: continue
            setattr(sched, attr, bud)
            for rep in range(6):
                o = names[:]; random.Random(rep).shuffle(o)
                for n in o:
                    b.activate(n); time.sleep(.1); its.clear(); t = time.perf_counter(); add(L, 1)
                    while b.eng.has_unfinished_requests(): b.eng.step()
                    if rep: w(dict(kind="prefill", variant=n, sms=b.variants[n].granted, L=L, budget=bud, ms=(time.perf_counter() - t) * 1e3, chunks=[i[1] for i in its if i[1]]))
    # B. open-loop serving. Capacity from a saturated native pilot; the same absolute rates are offered to every variant.
    for wi, (wl, (L, out)) in enumerate({"1k_in_128_out": (1024, 128), "1k_in_1k_out": (1024, 1024)}.items()):
        setattr(sched, attr, 2048); b.activate("native"); t = time.perf_counter(); n0 = 192
        for _ in range(n0): add(L, out)
        while b.eng.has_unfinished_requests(): b.eng.step()
        cap = n0 / (time.perf_counter() - t); meas = cap; cap = float(a.caps.split(",")[wi]) if a.caps else cap; w(dict(kind="capacity", workload=wl, req_s=cap, measured_req_s=meas))
        for load in (0.3, 0.8, 1.2):
            for bud in ((2048,) if load != 0.8 else (512, 2048, 8192)):
                gaps = np.random.default_rng(SEED).exponential(1 / (load * cap), int(load * cap * a.secs) + 1); arr = np.cumsum(gaps)
                for n in names[a.order % len(names):] + names[:a.order % len(names)]:
                    setattr(sched, attr, bud); b.activate(n); its.clear(); seen, last, itl = {}, {}, []; due = {}; i = 0; done = 0; qmax = 0; t0 = time.perf_counter(); tpot = {}
                    while i < len(arr) or b.eng.has_unfinished_requests():
                        now = time.perf_counter() - t0
                        while i < len(arr) and arr[i] <= now: due[add(L, out)] = arr[i]; i += 1
                        if not b.eng.has_unfinished_requests(): time.sleep(max(0, arr[i] - (time.perf_counter() - t0))); continue
                        for r in b.eng.step():
                            now = time.perf_counter() - t0; k = r.request_id.split("-")[0]; m = len(r.outputs[0].token_ids)
                            if k not in seen: seen[k] = now
                            else: itl.append((now - last[k]) * 1e3)
                            last[k] = now
                            if r.finished: done += 1; tpot[k] = (now - seen[k]) * 1e3 / (out - 1)
                        qmax = max(qmax, len(sched.waiting))
                    T = time.perf_counter() - t0; torch.cuda.current_stream().synchronize(); ttft = [(seen[k] - due[k]) * 1e3 for k in due]; cl = {}
                    for x, y in zip(its, its[1:]):
                        c = "decode" if x[1] == x[2] else "prefill" if x[2] == 0 else "mixed"; e = min(x[3].elapsed_time(y[3]), 1e4); cl.setdefault(c, [0, 0.0]); cl[c][0] += 1; cl[c][1] += e
                    q = lambda v: [float(np.percentile(v, z)) for z in (50, 95, 99)]
                    good = sum((seen[k] - due[k]) * 1e3 <= 500 and tpot[k] <= 15 for k in due)
                    r = dict(kind="serve", variant=n, sms=b.variants[n].granted, workload=wl, load=load, offered_req_s=len(arr) / arr[-1], budget=bud, requests=len(arr), tok_s=len(arr) * out / T, ttft_ms=q(ttft), itl_ms=q(itl), tpot_ms=q(list(tpot.values())), goodput_frac=good / len(arr), slo="TTFT<=500ms & TPOT<=15ms", max_waiting=qmax, iterations=cl, wall_s=T)
                    w(r); print("SERVE", wl, load, bud, n, round(r["tok_s"]), "ttft", [round(x) for x in r["ttft_ms"]], "tpot", [round(x, 2) for x in r["tpot_ms"]], "good", round(r["goodput_frac"], 3), {k: [v[0], round(v[1])] for k, v in cl.items()}, flush=True)
