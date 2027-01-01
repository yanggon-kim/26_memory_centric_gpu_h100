"""Correctness of the tuned DECODE path, teacher forced so that every variant sees identical histories.
 logits: the stock greedy continuation is forced; each step's logits are compared with stock and with an FP32-matmul control.
 nll:    held-out natural text is forced token by token through captured decode graphs; per-token loss per sequence.
Nothing here is timed."""
import argparse
import json
import traceback

import torch

import common
import culib
import kernels
from confirm import choice
from engine import Bench, Variant


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    lock = json.load(open(a.lock))
    try:
        b = Bench(a.model, max_batch=a.B, max_len=a.max_len, mem=a.mem)
        biased = {(W.shape[1], W.shape[0]): bi is not None for _, W, bi in b.weights()}
        kernels.buffers(a.B)
        st = dict(force=None, rec=None, i=0)
        orig = b.runner._sample

        def sample(logits, spec):
            out = orig(logits, spec)
            if st['rec'] is not None and logits is not None and logits.shape[0] == a.B:
                ids = b.runner.input_batch.req_ids
                row = [int(r.split('-')[0]) - st['base'] for r in ids]
                i = st['i']
                st['i'] += 1
                st['rec'](i, logits, row)
                if st['force'] is not None and i < st['force'].shape[1]:
                    t = st['force'][row, i]
                    s = out.sampled_token_ids
                    s.copy_(t.view_as(s).to(s.dtype))
            return out
        b.runner._sample = sample

        def run(prompts, steps, rec, force):
            """Decode `steps` tokens with the active variant. rec(i, logits, row)."""
            b.prompts = lambda B, L, corpus: prompts
            st.update(force=force, rec=rec, i=0, base=b._uid + 1)
            r = b.trial(len(prompts[0]), steps=steps - 5, settle=0, events=False)
            st['rec'] = None
            if b.replays == 0:
                raise RuntimeError('no graph replays')
            return r

        vs = [('S_F', None, {}, None), ('T_F', None, *choice(lock, full))]
        vs += [(f'T_{n}', n, *choice(lock, n)) for n in map(int, a.counts.split(','))]
        vs += [('FP32', None, {k: ('fp32',) for k in biased}, None)] if a.fp32 else []
        for nm, n, pr, at in vs:
            kernels.prepare(pr, a.B, biased)
            v = b.add(Variant(nm, n, idx=culib.balanced(n, full, cmap) if n else None, proj=pr, attn=at))
            w('variant', name=nm, info=v.info)
        names = [v[0] for v in vs]
        # 1. logits on shared histories
        base = b.prompts
        for corpus in ('bridge', 'heldout'):
            for L in (1024, 4096):
                pr = Bench.prompts(b, a.B, L, corpus)
                S = 25
                b.activate('S_F')
                tok = torch.tensor(run(pr, S, lambda *x: None, None)['tokens'], device='cuda')
                logs = {}
                for nm in names + ['S_F']:
                    b.activate(nm)
                    got = []

                    def rec(i, lg, row):
                        if i < S:
                            o = torch.empty_like(lg, dtype=torch.float32)
                            o[row] = lg.float()
                            got.append(o)
                    run(pr, S, rec, tok)
                    x = torch.stack(got)                       # [step, request, vocab]
                    if nm not in logs and nm in ('S_F', 'FP32'):
                        logs[nm] = x
                    for rn in ('S_F', 'FP32'):
                        if rn not in logs:
                            continue
                        y = logs[rn]
                        d = (x - y).abs()
                        top = y.topk(2, -1).values
                        gap, ne = top[..., 0] - top[..., 1], x.argmax(-1) != y.argmax(-1)
                        bad = bool((ne & (gap > 0.25)).any())
                        fin = bool(torch.isfinite(x).all())
                        w('logits', variant=nm, ref=rn, corpus=corpus, L=L, steps=len(got), finite=fin, max_abs=float(d.max()), rms=float((x - y).pow(2).mean().sqrt()),
                          argmax_diff=int(ne.sum()), max_gap_at_diff=float(gap[ne].max()) if ne.any() else 0.0, n=int(ne.numel()),
                          passed=fin and float(d.max()) <= 0.5 and not bad)
                        print('LOGITS', nm, 'vs', rn, corpus, L, round(float(d.max()), 4), int(ne.sum()), flush=True)
                    del x, got
                # FP32 is captured last, so score the earlier variants against it through stock
                del logs
        # 2. held-out text through the decode path
        ids = json.load(open(a.text))[a.model if a.model in json.load(open(a.text)) else 'all']
        seqs = [ids[i * a.stride: i * a.stride + a.L + a.steps + 1] for i in range(a.B * a.batches)]
        assert all(len(s) == a.L + a.steps + 1 for s in seqs), 'text too short'
        for k in range(a.batches):
            g = seqs[k * a.B:(k + 1) * a.B]
            pr = [s[:a.L] for s in g]
            tgt = torch.tensor([s[a.L:] for s in g], device='cuda')
            greedy = {}
            for nm in names:
                b.activate(nm)
                nll, am = torch.zeros(a.B, a.steps, device='cuda'), torch.zeros(a.B, a.steps, dtype=torch.long, device='cuda')

                def rec(i, lg, row):
                    if i < a.steps:
                        t = tgt[row, i]
                        nll[row, i] = -torch.log_softmax(lg.float(), -1)[torch.arange(a.B, device='cuda'), t]
                        am[row, i] = lg.argmax(-1)
                run(pr, a.steps, rec, tgt)
                greedy[nm] = am
                w('nll', variant=nm, batch=k, seq_nll=nll.mean(1).tolist(), agree=(am == greedy['S_F']).float().mean(1).tolist(), tokens=a.steps, replays=b.replays)
                print('NLL', nm, k, round(float(nll.mean()), 5), flush=True)
        w('done')
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--B', type=int, required=True)
    p.add_argument('--L', type=int, default=3584)
    p.add_argument('--steps', type=int, default=256)
    p.add_argument('--batches', type=int, default=4)
    p.add_argument('--stride', type=int, default=3840)
    p.add_argument('--counts', required=True)
    p.add_argument('--text', required=True)
    p.add_argument('--fp32', type=int, default=1)
    p.add_argument('--max-len', type=int, default=8192)
    p.add_argument('--mem', type=float, default=0.7)
    p.add_argument('--lock', required=True)
    p.add_argument('--out', required=True)
    main(p.parse_args())
