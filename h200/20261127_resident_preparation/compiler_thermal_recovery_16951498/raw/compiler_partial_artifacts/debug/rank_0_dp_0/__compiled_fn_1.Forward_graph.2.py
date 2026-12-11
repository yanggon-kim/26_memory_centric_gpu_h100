from __future__ import annotations
import torch
from torch import device
class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "bf16[s72, 40, 128]", arg1_1: "Sym(s72)", arg2_1: "bf16[5120, 5120]", arg3_1: "bf16[5120]", arg4_1: "bf16[s72, 5120]", arg5_1: "bf16[55296, 5120]", arg6_1: "bf16[5120, 27648]", arg7_1: "bf16[5120]"):
        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:529 in forward, code: return output.view(-1, hidden_size)
        view: "bf16[s72, 5120]" = torch.ops.aten.view.default(arg0_1, [-1, 5120]);  arg0_1 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        permute: "bf16[5120, 5120]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        mm: "bf16[s72, 5120]" = torch.ops.aten.mm.default(view, permute);  view = permute = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:99 in forward_native, code: self.weight.data if self.pass_weight_add else None,
        alias: "bf16[5120]" = torch.ops.aten.alias.default(arg3_1);  arg3_1 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/ir/op.py:528 in __call__, code: return self.torch_op(*args, **kwargs)
        fused_add_rms_norm = torch.ops.vllm_ir.fused_add_rms_norm.default(mm, arg4_1, alias, 1e-06);  mm = arg4_1 = alias = None
        getitem: "bf16[s72, 5120]" = fused_add_rms_norm[0]
        getitem_1: "bf16[s72, 5120]" = fused_add_rms_norm[1];  fused_add_rms_norm = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        permute_1: "bf16[5120, 55296]" = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        mm_1: "bf16[s72, 55296]" = torch.ops.aten.mm.default(getitem, permute_1);  getitem = permute_1 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:141 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
        slice_1: "bf16[s72, 27648]" = torch.ops.aten.slice.Tensor(mm_1, 1, 0, 27648)
        convert_element_type_4: "f32[s72, 27648]" = torch.ops.prims.convert_element_type.default(slice_1, torch.float32);  slice_1 = None
        neg: "f32[s72, 27648]" = torch.ops.aten.neg.default(convert_element_type_4)
        exp: "f32[s72, 27648]" = torch.ops.aten.exp.default(neg);  neg = None
        add_18: "f32[s72, 27648]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[s72, 27648]" = torch.ops.aten.div.Tensor(convert_element_type_4, add_18);  convert_element_type_4 = add_18 = None
        convert_element_type_5: "bf16[s72, 27648]" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        slice_2: "bf16[s72, 27648]" = torch.ops.aten.slice.Tensor(mm_1, 1, 27648, 9223372036854775807);  mm_1 = None
        mul_16: "bf16[s72, 27648]" = torch.ops.aten.mul.Tensor(convert_element_type_5, slice_2);  convert_element_type_5 = slice_2 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        permute_2: "bf16[27648, 5120]" = torch.ops.aten.permute.default(arg6_1, [1, 0]);  arg6_1 = None
        mm_2: "bf16[s72, 5120]" = torch.ops.aten.mm.default(mul_16, permute_2);  mul_16 = permute_2 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:99 in forward_native, code: self.weight.data if self.pass_weight_add else None,
        alias_1: "bf16[5120]" = torch.ops.aten.alias.default(arg7_1);  arg7_1 = None

        # File: /tmp/h200_assets_3449576_16951498_296pxbmh/runtime/lib/python3.10/site-packages/vllm/ir/op.py:528 in __call__, code: return self.torch_op(*args, **kwargs)
        fused_add_rms_norm_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(mm_2, getitem_1, alias_1, 1e-06);  mm_2 = getitem_1 = alias_1 = None
        getitem_2: "bf16[s72, 5120]" = fused_add_rms_norm_1[0];  fused_add_rms_norm_1 = None
        return (getitem_2,)
