"""P2/P3 tuning for one (model, batch, context): the same search at every CU count, full included.
 1. Every GEMM candidate for every projection shape, real weights of all layers streamed once per replay, captured graph.
 2. Every attention candidate on random paged KV of the real size, captured graph.
 3. The best three per part are combined and chosen by complete decoder step time on tuning prompts ('heldout' corpus).
Writes every candidate measured (--out) and the locked choices (--lock). Confirmation never runs here."""
import argparse
import json
import os
import statistics as S
import time
import traceback

import torch

import common
import culib
import hooks
import kernels
from engine import Bench, Variant


LIB = ('stock', 'wv', 'lt')      # round one: what the installed libraries offer. Round two adds the custom kernels


def graph_ms(stream, fn, reps):
    """Median ms per replay of fn captured on stream."""
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.graph(g, stream=stream):
        keep = fn()
    r = []
    with torch.cuda.stream(stream):
        g.replay()
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(stream)
            g.replay()
            e1.record(stream)
            r.append((e0, e1))
        torch.cuda.synchronize()
    del keep
    return S.median(a.elapsed_time(b) for a, b in r)


def stalled(path, limit=2.5):
    """Counts whose stream failed the (stricter) contention test in an earlier tuning run."""
    bad = set()
    for l in open(path):
        if l.startswith('{"kind": "launches"'):
            x = json.loads(l)
            s = x['info'].get('stream_us')
            if s and s[-1][1] > limit * s[-1][0]:
                bad.add(x['n'])
    return bad


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    counts = sorted([int(x) for x in a.counts.split(',')] if a.counts else common.COUNTS[full], reverse=True)
    B, L = a.B, a.L
    lock = {}
    if a.base_lock and os.path.exists(a.base_lock):        # repair: keep sound choices, retune only counts tuned on a stalled stream
        import glob
        base = json.load(open(a.base_lock))
        assert (base['model'], base['B'], base['L'], base['full']) == (a.model, B, L, full)
        if a.extra:                                        # boundary refinement: new counts only, everything else unchanged
            src, bad = ['refinement'], {int(x) for x in a.extra.split(',')} - {int(n) for n in base['counts']}
        else:
            src = glob.glob(a.base_tune)
            assert len(src) == 1, src
            bad = stalled(src[0])
        assert full not in bad
        lock = {n: c for n, c in base['counts'].items() if int(n) not in bad}
        counts = sorted(bad, reverse=True)
        w('repair', base=a.base_lock, source=src[0], retuned=counts)
        if not counts:
            json.dump(dict(base, repaired=[]), open(a.lock, 'w'), indent=1)
            w('done', s=0)
            tel.terminate()
            return
    try:
        b = Bench(a.model, max_batch=B, max_len=a.max_len, mem=a.mem)
        kernels.buffers(B)
        w('engine', model=a.model, B=B, L=L, attn=b.backend, async_scheduling=b.async_scheduling, block=b.eng.vllm_config.cache_config.block_size, counts=counts)
        idx = {n: culib.balanced(n, full, cmap) for n in counts}
        streams = {n: b.stream_for(Variant('x', n, idx=idx[n]))[0] for n in counts}
        groups = {}
        for nm, W, bias in b.weights():
            groups.setdefault((W.shape[1], W.shape[0]), []).append((nm, W, bias))
        biased = {k: g[0][2] is not None for k, g in groups.items()}
        gen = torch.Generator(device='cuda').manual_seed(7)
        from vllm.model_executor.layers import utils as U
        best = {n: {} for n in counts}
        t_start = time.time()
        for (i, o), g in ({} if a.attn_only else groups).items():
            g = g[:a.layers] if len(g) > 1 else g * 4
            X = torch.randn(B, i, device='cuda', dtype=torch.bfloat16, generator=gen)
            cands = kernels.gemm_candidates(i, o, B, biased[i, o], [n for n in counts])
            ref = torch.nn.functional.linear(X.double(), g[0][1].double(), g[0][2].double() if biased[i, o] else None)
            f = {}
            for c in cands:
                f[c] = (lambda x, W, bias: U.rocm_unquantized_gemm_impl(x, W, bias)) if c[0] == 'stock' else (lambda x, W, bias, c=c: hooks.GEMM[c[0]](x, W, bias, c[1:]))
            tol, ok = None, []
            for c in cands:
                try:
                    with torch.inference_mode():
                        y = f[c](X, g[0][1], g[0][2])
                    torch.cuda.synchronize()
                    e = float((y.double() - ref).abs().max() / ref.abs().max())
                except Exception as ex:
                    w('gemm_error', shape=[i, o], cand=c, error=str(ex)[:300])
                    continue
                tol = max(4 * e, 0.02) if tol is None else tol          # stock comes first
                if e <= tol:
                    ok.append(c)
                w('gemm_check', shape=[i, o], cand=c, max_rel_err=e, ok=e <= tol)
            for n in counts:
                res = []
                for c in ok:
                    try:
                        res.append((graph_ms(streams[n], lambda: [f[c](X, W, bias) for _, W, bias in g], 2), c))
                    except Exception as ex:
                        w('gemm_error', shape=[i, o], n=n, cand=c, error=str(ex)[:300])
                res.sort(key=lambda r: r[0])
                short = [c for _, c in res[:6]] + [c for _, c in res if c[0] in LIB][:2] + [('stock',)]
                fin = {c: [] for c in dict.fromkeys(short)}
                for _ in range(3):
                    for c in fin:
                        fin[c].append(graph_ms(streams[n], lambda: [f[c](X, W, bias) for _, W, bias in g], 5))
                rank = sorted(((S.median(v) * 1e3 / len(g), c) for c, v in fin.items()), key=lambda r: r[0])
                best[n][i, o] = [c for _, c in rank]
                gb = i * o * 2
                w('gemm', shape=[i, o], calls=len(g), n=n, rank=[[round(u, 3), list(c), round(gb / u / 1e6, 3)] for u, c in rank],
                  screen=[[round(u * 1e3 / len(g), 3), list(c)] for u, c in res])
                print('GEMM', a.model, B, (i, o), n, [(round(u, 2), c) for u, c in rank[:3]], 'stock', round(next(u for u, c in rank if c == ('stock',)), 2), flush=True)
            torch.cuda.empty_cache()
        w('phase', name='gemm', s=time.time() - t_start)

        # attention on synthetic KV: `reg` independent regions so that every call streams from HBM
        H, hkv = common.HEADS[a.model]
        from vllm.v1.attention.ops import chunked_prefill_paged_decode as C
        lens = torch.full((B,), L + 13, dtype=torch.int32, device='cuda')
        pages = (L + 13 + 15) // 16
        reg = max(2, min(8, int(4e9 / (B * pages * hkv * 128 * 16 * 4))))
        K = [torch.randn(B * pages, hkv, 16, 16, 8, device='cuda', dtype=torch.bfloat16, generator=gen) for _ in range(reg)]
        V = [torch.randn(B * pages, hkv, 128, 16, device='cuda', dtype=torch.bfloat16, generator=gen) for _ in range(reg)]
        pt = torch.zeros(B, a.max_len // 16, dtype=torch.int32, device='cuda')
        pt[:, :pages] = torch.randperm(B * pages, device='cuda', generator=gen).view(B, pages).int()
        q = torch.randn(B, H, 128, device='cuda', dtype=torch.bfloat16, generator=gen)
        one = torch.ones(1, device='cuda')
        qs = torch.arange(B + 1, dtype=torch.int32, device='cuda')
        P = (a.max_len + 255) // 256
        orig = C.ops.paged_attention_rocm
        scale = 128 ** -0.5

        def call(c, r, lens=lens):
            out = torch.empty(B, H, 128, dtype=torch.bfloat16, device='cuda')
            tmp = torch.empty(B, H, P, 128, dtype=torch.bfloat16, device='cuda')
            ex, mx = torch.empty(B, H, P, device='cuda'), torch.empty(B, H, P, device='cuda')
            kw = dict(scale=scale, block_tables=pt, seq_lens=lens, query_start_loc=qs, block_size=16, max_seq_len=a.max_len, alibi_slopes=None,
                      kv_cache_dtype='auto', k_scale=one, v_scale=one, fp8_out_scale=None)
            with hooks.use(B, attn=None if c[0] == 'stock' else c):
                orig(out, ex, mx, tmp, q, K[r], V[r], hkv, **kw)
            return out

        def exact(r, lens):
            o = torch.empty(B, H, 128, dtype=torch.float64, device='cuda')
            for j in range(B):
                n = int(lens[j])
                pg = pt[j, :(n + 15) // 16].long()
                k = K[r][pg].permute(1, 0, 3, 2, 4).reshape(hkv, -1, 128)[:, :n].double()
                v = V[r][pg].permute(1, 0, 3, 2).reshape(hkv, -1, 128)[:, :n].double()
                qq = q[j].view(hkv, H // hkv, 128).double()
                o[j] = (torch.softmax(qq @ k.transpose(1, 2) * scale, -1) @ v).reshape(H, 128)
            return o
        uneven = torch.randint(1, L + 14, (B,), dtype=torch.int32, device='cuda', generator=gen)
        uneven[0] = 1
        uneven[-1] = L + 13
        refs = [(lens, exact(0, lens)), (uneven, exact(1, uneven))]
        cands, ok, tol = kernels.attn_candidates(B, hkv, L), [], None
        for c in cands:
            try:
                e = [float((call(c, r, ln).double() - ref).abs().max()) for r, (ln, ref) in enumerate(refs)]
            except Exception as ex:
                w('attn_error', cand=c, error=str(ex)[:300])
                continue
            tol = [max(2 * x, 0.02) for x in e] if tol is None else tol
            good = all(x <= t for x, t in zip(e, tol))
            w('attn_check', cand=c, max_abs_err=e, ok=good)
            if good:
                ok.append(c)
        abest = {}
        for n in counts:
            fin = {}
            for c in ok:
                fin[c] = graph_ms(streams[n], lambda: [call(c, r) for r in range(reg)], 4)
            short = sorted(fin, key=fin.get)[:6] + [('stock',)]
            t = {c: [] for c in dict.fromkeys(short)}
            for _ in range(3):
                for c in t:
                    t[c].append(graph_ms(streams[n], lambda: [call(c, r) for r in range(reg)], 5))
            rank = sorted(((S.median(v) * 1e3 / reg, c) for c, v in t.items()), key=lambda r: r[0])
            abest[n] = [c for _, c in rank]
            w('attn', n=n, rank=[[round(u, 3), list(c)] for u, c in rank], screen=[[round(v * 1e3 / reg, 3), list(c)] for c, v in fin.items()])
            print('ATTN', a.model, B, n, [(round(u, 2), c) for u, c in rank[:3]], 'stock', round(next(u for u, c in rank if c == ('stock',)), 2), flush=True)
        del K, V, refs
        torch.cuda.empty_cache()
        w('phase', name='attn', s=time.time() - t_start)

        if a.attn_only:
            w('done', s=time.time() - t_start)
            return

        # selection in the complete decoder
        for n in counts:
            p1 = {k: r[0] for k, r in best[n].items()}
            p2 = {k: r[min(1, len(r) - 1)] for k, r in best[n].items()}
            st = {k: ('stock',) for k in best[n]}
            lb = {k: next(c for c in r if c[0] in LIB) for k, r in best[n].items()}
            a1 = next((c for c in abest[n] if c[0] != 'stock'), ('stock',))
            a2 = next((c for c in abest[n] if c[0] != 'stock' and c != a1), a1)
            combos = {'P1A1': (p1, a1), 'P1A2': (p1, a2), 'P1AS': (p1, ('stock',)), 'P2A1': (p2, a1), 'LIB': (lb, ('stock',)), 'PSAS': (st, ('stock',))}
            if str(full) in lock and n != full:           # the full GPU's winner is always a candidate
                combos['XF'] = (common.proj_load(lock[str(full)]['proj']), common.tup(lock[str(full)]['attn']))
            names = []
            for nm, (pr, at_) in combos.items():
                try:
                    kernels.prepare(pr, B, biased)
                    v = b.add(Variant(f'{nm}_{n}', n, idx=idx[n], proj=pr, attn=at_))
                    w('launches', n=n, combo=nm, info=v.info)
                    names.append(nm)
                except Exception:
                    w('combo_error', n=n, combo=nm, error=traceback.format_exc()[-1200:])
            ms = {nm: [] for nm in names}
            for k in range(a.trials + 1):
                for nm in names if k % 2 else names[::-1]:
                    b.activate(f'{nm}_{n}')
                    r = b.trial(L, corpus='heldout')
                    r.pop('tokens')
                    w('tune_trial', combo=nm, warm=k == 0, **r)
                    if k:
                        ms[nm].append(r['wall_ms'])
            med = {nm: S.median(v) for nm, v in ms.items()}
            pick = min(med, key=med.get)
            lock[str(n)] = dict(combo=pick, proj=common.proj_json(combos[pick][0]), attn=list(combos[pick][1]), ms=med, lib_proj=common.proj_json(lb), lib_is=min(('LIB', 'PSAS'), key=lambda c: med.get(c, 1e9)))
            w('lock', n=n, **lock[str(n)])
            print('LOCK', a.model, B, n, pick, {k: round(v, 3) for k, v in med.items()}, flush=True)
            for nm in names:
                b.drop(f'{nm}_{n}')
            json.dump(dict(model=a.model, B=B, L=L, full=full, job=os.environ.get('SLURM_JOB_ID'), counts=lock), open(a.lock + '.part', 'w'), indent=1)
        os.replace(a.lock + '.part', a.lock)
        w('done', s=time.time() - t_start)
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--B', type=int, required=True)
    p.add_argument('--L', type=int, default=4096)
    p.add_argument('--counts', default='')
    p.add_argument('--layers', type=int, default=16)
    p.add_argument('--trials', type=int, default=4)
    p.add_argument('--max-len', type=int, default=8192)
    p.add_argument('--mem', type=float, default=0.75)
    p.add_argument('--base-lock', default='')
    p.add_argument('--base-tune', default='')
    p.add_argument('--extra', default='', help='with --base-lock: additional counts to tune')
    p.add_argument('--attn-only', action='store_true')
    p.add_argument('--out', required=True)
    p.add_argument('--lock', required=True)
    main(p.parse_args())
