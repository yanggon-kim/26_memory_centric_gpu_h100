"""P8: wider cuBLASLt search. Same budget at every SM count, full GPU included.
Round 1: heuristic results for many SM targets (target kept in the identity). Round 2: explicit field mutations of the leaders,
validated by cublasLtMatmulAlgoCheck. Round 3: finalists and the incumbent re-timed from scratch; only these rows are kind="time".
Usage: p8_screen.py out.jsonl model B sms lock.json shapes"""
import json, random, sys, itertools
import torch
from proj import *
from proj import lt_exact
from proj_screen import SHAPES
TARGETS = [0, 40, 48, 56, 64, 72, 76, 80, 84, 88, 92, 96, 104, 112, 120, 128, 148]
WS = 32 << 20
if __name__ == "__main__":
    out, model, B, sms, lock, shapes = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(s) for s in sys.argv[4].split(",")], json.load(open(sys.argv[5])), sys.argv[6].split(",")
    f = open(out, "x"); w = lambda **r: (f.write(json.dumps(r) + "\n"), f.flush()); torch.manual_seed(0); rnd = random.Random(0); dev = "cuda"; torch.zeros(1, device=dev)
    ctx = {s: torch.cuda.GreenContext(num_sms=s) for s in sms}; streams = {s: c.Stream() for s, c in ctx.items()}; ws = torch.empty(WS, dtype=torch.uint8, device=dev)
    for name in shapes:
        inn, o, hb = SHAPES[model][name]; nb = inn * o * 2; N = max(4, -(-(768 << 20) // nb))
        Ws = [torch.randn(o, inn, device=dev, dtype=torch.float32).mul_(0.02).to(torch.bfloat16) for _ in range(N)]
        X = [torch.randn(B, inn, device=dev).to(torch.bfloat16), (torch.randn(B, inn, device=dev) * torch.logspace(-3, 1, inn, device=dev)).to(torch.bfloat16)]
        bias = torch.randn(o, device=dev).to(torch.bfloat16) if hb else None; bp = bias.data_ptr() if hb else None
        y = torch.empty(B, o, device=dev, dtype=torch.bfloat16); idx = {}
        ref = [(x.double() @ Ws[0].double().T + (bias.double() if hb else 0)) for x in X]; terr = [(torch.nn.functional.linear(x, Ws[0], bias).double() - r).abs().max().item() for x, r in zip(X, ref)]
        def run(n, x, j, st): ck(lib.lt_run(idx[n], st, Ws[j].data_ptr(), x.data_ptr(), bp, y.data_ptr(), ws.data_ptr(), WS))
        def add(n):
            if n in idx: return False
            i = lt_exact(n, inn, o, B, hb)
            if i is None or lib.lt_workspace(i) > WS: return False
            idx[n] = i; return True
        def ok(n, st):
            with torch.cuda.stream(st):
                for x, r, te in zip(X, ref, terr):
                    y.zero_(); run(n, x, 0, st.cuda_stream); torch.cuda.synchronize(); e = (y.double() - r).abs().max().item()
                    if not e <= 1.5 * te + 1e-6: return False
            return True
        def timing(names, s, reps):
            st = streams[s]; g = {}; res = {n: [] for n in names}; names = list(names)
            for n in names:
                g[n] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g[n], stream=st):
                    for j in range(N): run(n, X[0], j, st.cuda_stream)
            with torch.cuda.stream(st):
                for rep in range(reps + 1):
                    rnd.shuffle(names)
                    for n in names:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record(); g[n].replay(); b.record(); b.synchronize(); res[n].append(a.elapsed_time(b) * 1e3 / N)
            return {n: sorted(v[1:]) for n, v in res.items()}
        med = lambda v: v[len(v) // 2]
        seeds = {}
        for t in TARGETS:
            for n in lt_candidates(inn, o, B, hb, [t], 200): q = n.split("#")[0][3:]; x = f"ltx:{q}|{q}"; add(x) and seeds.setdefault(x.split("@")[0], x)
        # a count without a P2/P6 lock (80) uses the 72-SM choice as incumbent
        inc = {s: lock.get(str(s), lock["72"])["proj"][name] for s in sms}; incn = {s: ("ltx:{0}|{0}".format(c[1].split("#")[0][3:]) if c[0] == "lt" else None) for s, c in inc.items()}
        bad = {n for n in seeds.values() if not ok(n, streams[sms[0]])}; good = [n for n in seeds.values() if n not in bad]
        w(kind="round1", proj=name, distinct_with_target=len(idx), distinct_fields=len(seeds), bad=len(bad)); fields = [[int(v) for v in n.split(":")[1].split("@")[0].split(".")] for n in good]
        r1 = {s: timing(good, s, 3) for s in sms}
        for s in sms:   # rounds 2 and 3 are per SM count, equal budget
            lead = sorted(good, key=lambda n: med(r1[s][n]))[:5]; mut = []
            vals = [sorted({v[j] for v in fields}) for j in range(9)]; vals[2] = list(range(1, 13)) + [16]; vals[3] = sorted(set(vals[3]) | {0, 1, 2}); vals[4] = [0, 1]; vals[5] = sorted(set(vals[5]) | {0, 1, 2, 3})
            pool = []
            for n in lead:
                sd = n.split("|")[1]; v = [int(q) for q in n.split(":")[1].split("@")[0].split(".")]
                for j in (1, 2, 3, 4, 5, 6, 8): pool += [(v[:j] + [q] + v[j + 1:], sd) for q in vals[j] if q != v[j]]
                pool += [(v[:1] + [t, k] + v[3:], sd) for t in vals[1] for k in vals[2] if v[2] > 1]
            rnd.shuffle(pool); tried = 0
            for v, sd in pool:
                n = "ltx:" + ".".join(map(str, v)) + f"@{s}|{sd}"
                if n in idx: mut.append(n); continue
                tried += 1
                if add(n) and ok(n, streams[s]): mut.append(n)
                if len(mut) >= 120: break
            mut = list(dict.fromkeys(mut)); r2 = timing(mut, s, 3) if mut else {}
            allr = {**r1[s], **r2}; fin = sorted(allr, key=lambda n: med(allr[n]))[:8]
            fin += [n.split("@")[0] + f"@{t}|" + n.split("|")[1] for n in fin[:2] for t in (0, s, 72, 148)]; fin += [incn[s]] if incn[s] else []
            fin = [n for n in dict.fromkeys(fin) if (n in idx or add(n)) and ok(n, streams[s])]; r3 = timing(fin, s, 15)
            for n, v in r3.items(): w(kind="time", model=model, proj=name, B=B, sms=s, cand=["lt", n], us=med(v), raw=v, bytes=nb, incumbent=n == incn[s])
            best = min(r3, key=lambda n: med(r3[n])); iu = med(r3[incn[s]]) if incn[s] in r3 else float("nan")
            print(f"P8 {model} B{B} {name:8s} sm{s:3d} incumbent {iu:7.2f} best {med(r3[best]):7.2f} us ({100*(med(r3[best])/iu-1):+.1f}%) {best} seeds {len(good)} mutations {len(mut)}/{tried}", flush=True)
        del Ws; torch.cuda.empty_cache()
