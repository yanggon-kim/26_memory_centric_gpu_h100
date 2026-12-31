"""In-process vLLM engine with one captured graph set per SM allocation/configuration.

Every Variant owns a CUDA stream (native, or created from a Green Context), its own
FULL decode graphs captured on that stream, and optional capture-time patches.
"""
from __future__ import annotations
import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
import contextlib, hashlib, json, time
from dataclasses import dataclass, field
from typing import Any, Callable
import torch
from cuda.bindings import driver as drv

SEED = 20261013


def _ck(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"CUDA driver error {r[0]}")
    return r[1] if len(r) == 2 else r[1:]


@dataclass
class Variant:
    name: str
    sms: int | None = None                      # None = native unrestricted stream
    patch: Callable[[], Any] | None = None      # context manager factory, active for capture and runs
    config: dict = field(default_factory=dict)
    ctx: Any = None
    stream: Any = None
    graphs: dict = field(default_factory=dict)
    granted: int | None = None
    nodes: list = field(default_factory=list)


class Bench:
    def __init__(self, model, *, max_batch=8, max_len=8192, capture_sizes=(1, 8), async_scheduling=None,
                 mem=0.85, **kw):
        from vllm import LLM
        rev = json.load(open("b200/configs/model_revisions.json"))[model]
        args = dict(model=model, revision=rev, dtype="bfloat16", seed=SEED, max_model_len=max_len,
                    max_num_seqs=max_batch, max_num_batched_tokens=max(32768, max_len),
                    enable_prefix_caching=False, gpu_memory_utilization=mem, disable_log_stats=True,
                    compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY",
                                        "cudagraph_capture_sizes": sorted(capture_sizes)})
        if async_scheduling is not None:
            args["async_scheduling"] = async_scheduling
        args.update(kw)
        self.args = args
        self.llm = LLM(**args)
        self.eng = self.llm.llm_engine
        self.core = self.eng.engine_core.engine_core
        w = self.core.model_executor.driver_worker
        self.runner = getattr(w, "worker", w).model_runner
        self.mgr = self.runner.cudagraph_manager
        self.async_scheduling = bool(self.eng.vllm_config.scheduler_config.async_scheduling)
        self.vocab = self.eng.vllm_config.model_config.get_vocab_size()
        self.variants: dict[str, Variant] = {}
        self.active: Variant | None = None
        self._patch_cm = None
        self._uid = 0
        self._ev: list | None = None
        self.replays = 0
        self._hook()
        torch.cuda.graphs.register_graph_capture_end_hook(self._graph_nodes)

    # ---- instrumentation -------------------------------------------------
    def _hook(self):
        r, m, b = self.runner, self.mgr, self
        ex, st, rf, cap = r.execute_model, r.sample_tokens, m.run_fullgraph, type(m).__mro__[1].capture

        def execute_model(*a, **k):
            if b._ev is not None:
                e = torch.cuda.Event(enable_timing=True); e.record(b.active.stream); b._ev.append([e, None])
            return ex(*a, **k)

        def sample_tokens(*a, **k):
            o = st(*a, **k)
            if b._ev:
                e = torch.cuda.Event(enable_timing=True); e.record(b.active.stream); b._ev[-1][1] = e
            return o

        def run_fullgraph(*a, **k):
            b.replays += 1
            return rf(*a, **k)

        def capture(mgr, fn, desc="", stream=None):
            return cap(mgr, fn, desc, stream=b.active.stream if b.active else stream)

        r.execute_model, r.sample_tokens, m.run_fullgraph = execute_model, sample_tokens, run_fullgraph
        type(m).__mro__[1].capture = capture

    # ---- variants --------------------------------------------------------
    def add(self, v: Variant):
        if v.sms is None:
            v.stream = torch.cuda.Stream()
        else:
            v.ctx = torch.cuda.GreenContext(num_sms=v.sms)
            v.stream = v.ctx.Stream()
        h = drv.CUstream(v.stream.cuda_stream)
        v.granted = int(_ck(drv.cuStreamGetDevResource(h, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)).sm.smCount)
        self.variants[v.name] = v
        self.activate(v.name, capturing=True)
        self.mgr.graphs = v.graphs
        self.runner.capture_model()
        torch.cuda.synchronize()
        assert v.graphs, "no graphs captured"
        return v

    def activate(self, name, capturing=False):
        v = self.variants[name]
        torch.cuda.synchronize()
        if self._patch_cm is not None:
            self._patch_cm.__exit__(None, None, None); self._patch_cm = None
        if v.patch is not None:
            self._patch_cm = v.patch(); self._patch_cm.__enter__()
        torch.cuda.set_stream(v.stream)
        self.runner.__dict__.pop("main_stream", None)
        self.active = v
        if not capturing:
            assert v.graphs
            self.mgr.graphs = v.graphs

    # ---- one pure-decode trial --------------------------------------------
    def prompts(self, B, L, corpus="bridge"):
        if corpus == "bridge":
            return [[(i + 3 * j) % 10000 for i in range(L)] for j in range(B)]
        g = torch.Generator().manual_seed(SEED + 1)
        return torch.randint(0, min(self.vocab, 150000), (B, L), generator=g).tolist()

    def trial(self, B, L, *, steps=20, skip=4, corpus="bridge", events=True, settle=0.3, probe=None, post=None):
        post_probe = post or probe
        from vllm import SamplingParams
        n_out = 1 + skip + steps
        sp = SamplingParams(temperature=0, max_tokens=n_out + 1, ignore_eos=True, detokenize=False)
        ids = []
        for p in self.prompts(B, L, corpus):
            self._uid += 1; ids.append(str(self._uid))
            self.eng.add_request(ids[-1], {"prompt_token_ids": p}, sp)
        pre = post = None; toks = {}; stamps = []; self._ev = [] if events else None; self.replays = 0
        prefill_ticks = 0
        while self.eng.has_unfinished_requests():
            before = {k: len(v) for k, v in toks.items()}
            outs = self.eng.step()
            t = time.perf_counter()
            for o in outs:
                toks[o.request_id] = list(o.outputs[0].token_ids)
            adv = {k: len(v) - before.get(k, 0) for k, v in toks.items()}
            adv = {k: a for k, a in adv.items() if a}
            if not adv:
                prefill_ticks += 1; continue
            if len(adv) != B or set(adv.values()) != {1}:
                raise RuntimeError(f"batch drift: {adv}")
            stamps.append(t)
            if len(stamps) == 1 and settle:
                time.sleep(settle)          # let the prefill power excursion and its clock drop decay
                pre = probe() if probe else None
            if len(stamps) == skip + steps + 1:
                post = post_probe() if post_probe else None
        torch.cuda.synchronize()
        ev, self._ev = self._ev, None
        assert len(stamps) == n_out + 1, len(stamps)
        toks = {k: v[:n_out] for k, v in toks.items()}
        seq = [toks[k] for k in sorted(toks, key=lambda s: int(s.split("-")[0]))]
        r = dict(variant=self.active.name, sms=self.active.granted, native=self.active.sms is None, B=B, L=L,
                 steps=steps, corpus=corpus,
                 settle=settle, pre=pre, post=post, wall_ms=(stamps[skip + steps] - stamps[skip]) * 1e3 / steps, replays=self.replays,
                 token_sha=hashlib.sha256(json.dumps(seq).encode()).hexdigest()[:16], tokens=seq)
        if ev:
            ev = [e for e in ev if e[1] is not None]
            r["gpu_batches"] = len(ev)
            # batch 0 = prefill; batch skip..skip+steps bound the timed window
            a, b = ev[skip], ev[skip + steps]
            r["gpu_period_ms"] = a[1].elapsed_time(b[1]) / steps
            r["gpu_span_ms"] = sum(e[0].elapsed_time(e[1]) for e in ev[skip + 1: skip + steps + 1]) / steps
        r["tok_s"] = 1e3 * B / r["wall_ms"]
        return r

    # ---- proof -------------------------------------------------------------
    def _graph_nodes(self, graph):
        """Capture-end hook: context of every kernel node, read from the live production graph."""
        v = self.active
        if v is None:
            return
        want = int(v.ctx._context) if v.ctx else int(_ck(drv.cuCtxGetCurrent()))
        raw = drv.CUgraph(int(graph.raw_cuda_graph()))
        n = _ck(drv.cuGraphGetNodes(raw, 0))[1]
        types, ctxs = {}, {}
        for x in _ck(drv.cuGraphGetNodes(raw, n))[0]:
            t = _ck(drv.cuGraphNodeGetType(x)); tn = getattr(t, "name", str(t)); types[tn] = types.get(tn, 0) + 1
            if t == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                c = int(_ck(drv.cuGraphKernelNodeGetParams(x)).ctx); ctxs[c] = ctxs.get(c, 0) + 1
        v.nodes.append(dict(node_types=types, kernel_nodes=sum(ctxs.values()), in_expected_ctx=ctxs.get(want, 0),
                            other={hex(k): c for k, c in ctxs.items() if k != want}))
