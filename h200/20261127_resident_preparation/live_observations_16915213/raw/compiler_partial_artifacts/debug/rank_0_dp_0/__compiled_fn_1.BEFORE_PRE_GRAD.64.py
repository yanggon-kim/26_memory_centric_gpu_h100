from __future__ import annotations
import torch
from torch import device
class GraphModule(torch.nn.Module):
    def forward(self, output_255: "bf16[s72, 40, 128]", s72: "Sym(s72)", l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 5120]", l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", residual_125: "bf16[s72, 5120]", l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[55296, 5120]", l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 27648]", l_self_modules_norm_parameters_weight_: "bf16[5120]"):
        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: return output.view(-1, hidden_size)
        view: "bf16[s72, 5120]" = output_255.view(-1, 5120);  output_255 = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        linear: "bf16[s72, 5120]" = torch._C._nn.linear(view, l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_ = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:99 in forward_native, code: self.weight.data if self.pass_weight_add else None,
        _get_data_attr: "bf16[5120]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_ = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/ir/op.py:528 in __call__, code: return self.torch_op(*args, **kwargs)
        fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_125, _get_data_attr, 1e-06, None);  linear = residual_125 = _get_data_attr = None
        getitem: "bf16[s72, 5120]" = fused_add_rms_norm_maybe_inplace[0]
        getitem_1: "bf16[s72, 5120]" = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        linear_1: "bf16[s72, 55296]" = torch._C._nn.linear(getitem, l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_ = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:141 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
        getitem_2: "bf16[s72, 27648]" = linear_1[(Ellipsis, slice(None, 27648, None))]
        silu: "bf16[s72, 27648]" = torch.nn.functional.silu(getitem_2);  getitem_2 = None
        getitem_3: "bf16[s72, 27648]" = linear_1[(Ellipsis, slice(27648, None, None))];  linear_1 = None
        mul: "bf16[s72, 27648]" = silu * getitem_3;  silu = getitem_3 = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        linear_2: "bf16[s72, 5120]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_ = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:99 in forward_native, code: self.weight.data if self.pass_weight_add else None,
        _get_data_attr_1: "bf16[5120]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None

        # File: /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/vllm/ir/op.py:528 in __call__, code: return self.torch_op(*args, **kwargs)
        fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
        getitem_4: "bf16[s72, 5120]" = fused_add_rms_norm_maybe_inplace_1[0];  fused_add_rms_norm_maybe_inplace_1 = None
        return [getitem_4]
