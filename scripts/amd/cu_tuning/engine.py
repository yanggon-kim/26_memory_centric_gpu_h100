"""In-process vLLM 0.23 engine with one captured HIP graph set per variant (CU restriction x kernel choice).

AMD port of b200/scripts/engine.py (commit 409b96c6): same prompts, 0.3 s settle after the prefill barrier, four
untimed decode ticks, 20 timed growing steps, one trailing output. A variant owns a HIP stream (native, CU-masked, or from
a HIP execution context), its own FULL decode graphs captured on that stream, and capture-time kernel choices.
"""
import os
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
import contextlib
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Any

import torch

import culib
import hooks

SEED = 20261013
REV = {'1.5B': '989aa7980e4cf806f80c7fef2b1adb7bc71aa306', '7B': 'a09a35458c702b33eeacc393d103063234e8bc28',
       '14B': 'cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8', '32B': '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'}


@dataclass
class Variant:
    name: str
    n: int | None = None              # None: native default-mask stream
    mech: str = 'mask'                # mask | ctx
    idx: list | None = None           # mask bit positions
    proj: dict = field(default_factory=dict)
    attn: tuple | None = None
    cus: int | None = None            # grid-only override of num_compute_units
    mark: bool = False
    by_B: dict = field(default_factory=dict)      # {batch: (proj, attn)} for dynamic serving
    stream: Any = None
    graphs: dict = field(default_factory=dict)
    recs: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


class Bench:
    def __init__(self, model, *, max_batch=8, max_len=8192, mem=0.85, install=True, dedicated_copy=True, **kw):
        if install:
            hooks.install()
        from vllm import LLM
        snap = f"{os.environ['HF_HOME']}/hub/models--Qwen--Qwen2.5-{model}-Instruct/snapshots/{REV[model]}"
        args = dict(model=snap, dtype='bfloat16', seed=SEED, max_model_len=max_len, max_num_seqs=max_batch,
                    max_num_batched_tokens=max(32768, max_batch * (4096 if max_len <= 8192 else max_len)), enable_prefix_caching=False,
                    gpu_memory_utilization=mem, disable_log_stats=True,
                    compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY', 'cudagraph_capture_sizes': [max_batch]})
        args.update(kw)
        self.args, self.model, self.B = args, model, max_batch
        with hooks.use(max_batch) if install else contextlib.nullcontext():
            self.llm = LLM(**args)
        self.eng = self.llm.llm_engine
        self.core = self.eng.engine_core.engine_core
        w = self.core.model_executor.driver_worker
        self.runner = getattr(w, 'worker', w).model_runner
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        ws = [x for x in CUDAGraphWrapper._all_instances if x.concrete_cudagraph_entries]
        assert len(ws) == 1, f'{len(ws)} graph wrappers with graphs'
        self.wrap = ws[0]
        self.full = torch.cuda.get_device_properties(0).multi_processor_count
        self.async_scheduling = bool(self.eng.vllm_config.scheduler_config.async_scheduling)
        self.vocab = self.eng.vllm_config.model_config.get_vocab_size()
        self.backend = self.attn_backend()
        self.default_stream = torch.cuda.current_stream()
        v = Variant('startup', stream=self.default_stream, graphs=self.wrap.concrete_cudagraph_entries)
        self.variants, self.active = {'startup': v}, v
        self.streams = {}
        # The output-copy stream waits on the decode stream in every step. Give it a dedicated hardware queue, so that the
        # contention test in stream_for stays valid: a pooled native stream can move to another queue (and pipe) later.
        self.waiter = None
        if self.async_scheduling and dedicated_copy:
            self.waiter = self.runner.async_output_copy_stream = torch.cuda.ExternalStream(culib.raw_stream(range(self.full), self.full))
            v.info['stream_us'] = culib.contention(self.default_stream, self.waiter, self.full)
        self._cm, self._uid, self._ev, self.replays = None, 0, None, 0
        self._hook()

    def attn_backend(self):
        for m in self.runner.model.modules():
            if hasattr(m, 'attn_backend') or type(m).__name__ == 'Attention':
                return type(getattr(m, 'impl', m)).__name__
        return None

    def _hook(self):
        r, b = self.runner, self
        ex, st = r.execute_model, r.sample_tokens

        def execute_model(*a, **k):
            if b._ev is not None:
                e = torch.cuda.Event(enable_timing=True)
                e.record(b.active.stream)
                b._ev.append([e, None])
            return ex(*a, **k)

        def sample_tokens(*a, **k):
            o = st(*a, **k)
            if b._ev:
                e = torch.cuda.Event(enable_timing=True)
                e.record(b.active.stream)
                b._ev[-1][1] = e
            return o
        r.execute_model, r.sample_tokens = execute_model, sample_tokens
        rep = torch.cuda.CUDAGraph.replay

        def replay(g):
            b.replays += 1
            return rep(g)
        torch.cuda.CUDAGraph.replay = replay

    def weights(self):
        """[(name, weight, bias)] of every distinct 2-D projection, LM head last."""
        seen, out = set(), []
        for n, m in self.runner.model.named_modules():
            w = getattr(m, 'weight', None)
            if w is not None and w.dim() == 2 and hasattr(m, 'quant_method') and w.data_ptr() not in seen \
                    and 'embed_tokens' not in n:
                seen.add(w.data_ptr())
                out.append((n, w.data, getattr(m, 'bias', None)))
        if not any('lm_head' in n for n, _, _ in out):      # tied embeddings (1.5B)
            out += [(n, m.weight.data, None) for n, m in self.runner.model.named_modules() if 'embed_tokens' in n][:1]
        return out

    def patch(self, v):
        mark = {'at': {w: r for w, r in v.recs.values()}} if v.mark else None
        return hooks.use(self.B, v.proj, v.attn, v.cus, mark, v.by_B)

    def stream_for(self, v):
        """One stream per restriction, shared by every variant that uses it, and never one that is slowed by the pending
        wait of vLLM's async output copy stream (same hardware pipe; jobs 643727/643728)."""
        idx = None if v.n is None and v.idx is None else tuple(v.idx if v.idx is not None else range(v.n))
        key = (v.mech, v.n if v.mech == 'ctx' else idx)
        if key not in self.streams:
            def make():
                if idx is None:
                    return torch.cuda.Stream()
                if v.mech == 'mask':
                    raw = culib.raw_stream(idx, self.full)
                    assert culib.get_mask(raw, self.full) == sorted(idx), 'mask readback differs'
                    return torch.cuda.ExternalStream(raw)
                ctx, st, info = ctypes.c_void_p(), ctypes.c_void_p(), (ctypes.c_uint * 5)()
                culib.ck(culib.lib.cu_ctx_stream(v.n, ctypes.byref(ctx), ctypes.byref(st), info), f'context call {info[4]}')
                return torch.cuda.ExternalStream(st.value)
            self.streams[key] = culib.pick_stream(make, self.waiter, self.full)
        return self.streams[key]

    def add(self, v: Variant):
        v.stream, v.info['stream_us'] = self.stream_for(v)
        if v.mark:
            ws = self.weights()
            pick = {'entry': ws[0], 'interior': ws[len(ws) // 2], 'exit': ws[-2], 'lm_head': ws[-1]}
            v.recs = {s: (w.data_ptr(), culib.rec_buffer()) for s, (_, w, _) in pick.items()}
        self.variants[v.name] = v
        self.activate(v.name, capturing=True)
        hooks.ACTIVE['launches'] = {}
        self.runner.capture_model()
        torch.cuda.synchronize()
        v.graphs = self.wrap.concrete_cudagraph_entries
        assert any(e.cudagraph is not None for e in v.graphs.values()), 'no graphs captured'
        v.info['launches'] = {' '.join(map(str, k)): c for k, c in hooks.ACTIVE['launches'].items()}
        return v

    def drop(self, name):
        v = self.variants.pop(name)
        if self.active is v:
            self.activate('startup')
        v.graphs.clear()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def activate(self, name, capturing=False):
        v = self.variants[name]
        torch.cuda.synchronize()
        if self._cm is not None:
            self._cm.__exit__(None, None, None)
        self._cm = self.patch(v)
        self._cm.__enter__()
        torch.cuda.set_stream(v.stream)
        self.active = v
        self.wrap.concrete_cudagraph_entries = {} if capturing else v.graphs

    def prompts(self, B, L, corpus='bridge'):
        if corpus == 'bridge':
            return [[(i + 3 * j) % 10000 for i in range(L)] for j in range(B)]
        g = torch.Generator().manual_seed(SEED + 1)
        return torch.randint(0, min(self.vocab, 150000), (B, L), generator=g).tolist()

    def trial(self, L, *, B=None, steps=20, skip=4, corpus='bridge', events=True, settle=0.3, on_window=None):
        from vllm import SamplingParams
        B = B or self.B
        n_out = 1 + skip + steps
        sp = SamplingParams(temperature=0, max_tokens=n_out + 1, ignore_eos=True, detokenize=False)
        for p in self.prompts(B, L, corpus):
            self._uid += 1
            self.eng.add_request(str(self._uid), {'prompt_token_ids': p}, sp)
        toks, stamps, walls = {}, [], []
        torch.cuda.synchronize()
        t_in = time.perf_counter()
        self._ev, self.replays, silent = ([] if events else None), 0, 0
        while self.eng.has_unfinished_requests():
            before = {k: len(v) for k, v in toks.items()}
            outs = self.eng.step()
            t = time.perf_counter()
            for o in outs:
                toks[o.request_id] = list(o.outputs[0].token_ids)
            adv = {k: len(v) - before.get(k, 0) for k, v in toks.items()}
            adv = {k: a for k, a in adv.items() if a}
            if not adv:
                silent += 1
                continue
            if len(adv) != B or set(adv.values()) != {1}:
                raise RuntimeError(f'batch drift: {adv}')
            stamps.append(t)
            walls.append(time.time())
            if len(stamps) == 1 and settle:
                time.sleep(settle)
            if on_window and len(stamps) == skip + 1:
                on_window(0)
            if on_window and len(stamps) == skip + steps + 1:
                on_window(1)
        torch.cuda.synchronize()
        ev, self._ev = self._ev, None
        assert len(stamps) == n_out + 1, len(stamps)
        seq = [toks[k][:n_out] for k in sorted(toks, key=lambda s: int(s.split('-')[0]))]
        r = dict(variant=self.active.name, n=self.active.n, B=B, L=L, steps=steps, corpus=corpus, settle=settle,
                 wall_ms=(stamps[skip + steps] - stamps[skip]) * 1e3 / steps, t0=walls[skip], t1=walls[skip + steps],
                 replays=self.replays, silent_steps=silent,
                 token_sha=hashlib.sha256(json.dumps(seq).encode()).hexdigest()[:16], tokens=seq)
        if ev:
            ev = [e for e in ev if e[1] is not None]
            a, b = ev[skip], ev[skip + steps]
            r['gpu_period_ms'] = a[1].elapsed_time(b[1]) / steps
            r['gpu_span_ms'] = sum(e[0].elapsed_time(e[1]) for e in ev[skip + 1: skip + steps + 1]) / steps
        r['tok_s'] = 1e3 * B / r['wall_ms']
        r['prefill_ms'] = (stamps[0] - t_in) * 1e3          # whole-batch prompt processing to the first token of every request
        return r

    def placement(self, L):
        """Run one trial of the active marked variant; distinct physical CUs seen at each marker site in that trial's
        decode steps (graph replay for entry/interior/exit, eager for lm_head)."""
        v = self.active
        assert v.mark
        for _, rec in v.recs.values():
            rec.zero_()
        torch.cuda.synchronize()
        r = self.trial(L, settle=0)
        return {s: culib.keys(rec) for s, (_, rec) in v.recs.items()}, r
