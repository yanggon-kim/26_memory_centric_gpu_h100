"""Replaceable decode kernels inside vLLM 0.23 on ROCm. install() must run before the engine is built.

Linear layers go through one opaque op (cut_linear). With no active choice it calls vLLM's own
rocm_unquantized_gemm_impl unchanged, and attention calls vLLM's own paged_attention_rocm unchanged: that is stock.
Everything is chosen at graph-capture time, so a replayed graph carries no wrapper cost.
"""
import contextlib
import torch

ACTIVE = {'proj': {}, 'attn': None, 'cus': None, 'mark': None, 'B': None, 'by_B': {}, 'launches': {}}
GEMM = {}   # family -> f(x, weight, bias, params) -> y, filled by kernels.py
ATTN = {}   # family -> f(original, args, kwargs, params) -> None


def count(*key):
    ACTIVE['launches'][key] = ACTIVE['launches'].get(key, 0) + 1


def linear_impl(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    from vllm.model_executor.layers import utils as U
    dyn = ACTIVE['by_B'].get(x.shape[0]) if x.dim() == 2 else None      # serving: choices per captured batch size
    decode = x.dim() == 2 and (x.shape[0] == ACTIVE['B'] or dyn is not None)
    k = (weight.shape[1], weight.shape[0])
    ch = (dyn[0] if dyn else ACTIVE['proj']).get(k) if decode else None
    if ch is not None and ch[0] != 'stock':
        y = GEMM[ch[0]](x, weight, bias, ch[1:])
        count('linear', k, *ch)
    else:
        y = U.rocm_unquantized_gemm_impl(x, weight, bias)
        if decode:
            count('linear', k, 'stock')
    mk = ACTIVE['mark']
    if mk is not None and decode and weight.data_ptr() in mk['at']:
        import culib
        culib.marker(torch.cuda.current_stream().cuda_stream, mk['at'][weight.data_ptr()])
    return y


def _fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


_done = False


def install():
    global _done
    if _done:
        return
    _done = True
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm.model_executor.layers import linear as L, utils as U, vocab_parallel_embedding as V
    direct_register_custom_op(op_name='cut_linear', op_func=linear_impl, fake_impl=_fake)

    def dispatch():
        return lambda layer, x, weight, bias=None: torch.ops.vllm.cut_linear(x, weight, bias)
    U.dispatch_unquantized_gemm = L.dispatch_unquantized_gemm = V.dispatch_unquantized_gemm = dispatch

    ncu = U.num_compute_units
    U.num_compute_units = lambda *a: ACTIVE['cus'] or ncu(*a)   # the historical grid-only override, per variant

    from vllm.v1.attention.ops import chunked_prefill_paged_decode as C
    orig = C.ops.paged_attention_rocm

    def paged(*a, **k):
        ch, q = ACTIVE['attn'], a[4]
        nb = k['block_tables'].shape[0]
        dyn = ACTIVE['by_B'].get(nb) if q.shape[0] == nb else None
        if dyn:
            ch = dyn[1]
        decode = q.shape[0] == nb and (nb == ACTIVE['B'] or dyn is not None)
        if decode and ch is not None and ch[0] != 'stock':
            ATTN[ch[0]](orig, a, k, ch[1:])
            count('attn', *ch)
        else:
            orig(*a, **k)
            if decode:
                count('attn', 'stock')
    C.ops.paged_attention_rocm = paged


@contextlib.contextmanager
def use(B, proj=None, attn=None, cus=None, mark=None, by_B=None):
    old = dict(ACTIVE)
    ACTIVE.update(B=B, proj=proj or {}, attn=attn, cus=cus, mark=mark, by_B=by_B or {})
    try:
        yield
    finally:
        ACTIVE.update({k: old[k] for k in ('B', 'proj', 'attn', 'cus', 'mark', 'by_B')})
