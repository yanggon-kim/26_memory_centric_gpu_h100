"""Decoder integration of tuned projections and attention.

install() must run before the engine is built. It replaces vLLM's unquantized CUDA matmul with one opaque op
whose runtime behaviour is chosen per Variant; with no active choice it calls torch's F.linear, i.e. stock.
"""
import contextlib
import torch
from proj import Frag, ck, lib, lt_candidates, lt_exact

ACTIVE = {"proj": {}, "count": {}}          # proj: {(in,out): choice}; count: tuned launches at capture/eager
_packed, _lt, _buf = {}, {}, {}

def _bufs(dev):
    if not _buf:
        _buf["acc"] = torch.zeros(2000 * 1024, device=dev); _buf["cnt"] = torch.zeros(2000, dtype=torch.int32, device=dev)
        _buf["ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    return _buf

def prepare(weights, configs, B):
    """Allocate packed weights and resolve algorithms outside graph capture."""
    with torch.inference_mode():
        d = torch.cuda.default_stream().cuda_stream
        for W, bias in weights:
            key = (W.shape[1], W.shape[0]); b = _bufs(W.device)
            for c in configs:
                ch = c.get(key)
                if ch and ch[0] == "frag" and W.data_ptr() not in _packed: _packed[W.data_ptr()] = Frag(W, d)
                if ch and ch[0] == "lt" and (key, B, ch[1]) not in _lt:
                    if ch[1].startswith("ltx:"):
                        i = _lt[key, B, ch[1]] = lt_exact(ch[1], *key, B, bias); assert i is not None, ch; continue
                    tgt = int(ch[1].split("@")[1].split("#")[0])
                    for n, i in lt_candidates(*key, B, bias, [tgt]).items(): _lt[key, B, n.split("@")[0]] = i
                    _lt[key, B, ch[1]] = _lt[key, B, ch[1].split("@")[0]]
        torch.cuda.synchronize()

def linear_impl(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    key = (weight.shape[1], weight.shape[0]); ch = ACTIVE["proj"].get(key)
    if ch is not None and x.dim() == 2 and x.shape[0] == ch[-1]:
        B = x.shape[0]; b = _buf; st = torch.cuda.current_stream().cuda_stream
        ACTIVE["count"][key, ch[0]] = ACTIVE["count"].get((key, ch[0]), 0) + 1
        bp = bias.data_ptr() if bias is not None else None
        if ch[0] == "fp32":  # accuracy reference only, never timed
            return torch.nn.functional.linear(x.float(), weight.float(), bias.float() if bias is not None else None).to(x.dtype)
        if ch[0] == "skinny":
            from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import shape_dynamic_skinny_gemm
            assert bias is None; return shape_dynamic_skinny_gemm(x, weight, ch[1])
        x = x.contiguous(); y = torch.empty(B, key[1], dtype=x.dtype, device=x.device)
        if ch[0] == "frag":
            ck(lib.frag_run(st, _packed[weight.data_ptr()].P.data_ptr(), x.data_ptr(), bp, y.data_ptr(), b["acc"].data_ptr(), b["cnt"].data_ptr(), *key, B, ch[1], ch[2]))
        else:
            ck(lib.lt_run(_lt[key, B, ch[1]], st, weight.data_ptr(), x.data_ptr(), bp, y.data_ptr(), b["ws"].data_ptr(), b["ws"].numel()))
        return y
    return torch.nn.functional.linear(x, weight, bias)

def _fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))

_installed = False
def install():
    global _installed
    if _installed: return
    _installed = True
    from vllm.model_executor.layers import utils as U
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(op_name="b200_linear", op_func=linear_impl, fake_impl=_fake)
    U.cuda_unquantized_gemm = lambda layer, x, weight, bias=None: torch.ops.vllm.b200_linear(x, weight, bias)

def model_weights(bench):
    """(weight, has_bias) for each distinct decoder projection, plus the LM head."""
    seen, r = set(), []
    for n, m in bench.runner.model.named_modules():
        w = getattr(m, "weight", None)
        if w is not None and w.dim() == 2 and hasattr(m, "quant_method") and w.data_ptr() not in seen:
            seen.add(w.data_ptr()); r.append((w.data, getattr(m, "bias", None) is not None))
    return r

@contextlib.contextmanager
def use(bench, proj, sm_target=None, paged_backend=None):
    """Activate a configuration for capture and eager sampling."""
    import flashinfer.decode as fd
    old, osm = ACTIVE["proj"], fd.get_device_sm_count; impls = []
    ACTIVE["proj"] = proj
    if sm_target: fd.get_device_sm_count = lambda dev: sm_target
    if paged_backend:
        for m in bench.runner.model.modules():
            i = getattr(m, "impl", None)
            if hasattr(i, "_paged_backend"): impls.append((i, i._paged_backend)); i._paged_backend = paged_backend
    try: yield
    finally:
        ACTIVE["proj"] = old; fd.get_device_sm_count = osm
        for i, b in impls: i._paged_backend = b
