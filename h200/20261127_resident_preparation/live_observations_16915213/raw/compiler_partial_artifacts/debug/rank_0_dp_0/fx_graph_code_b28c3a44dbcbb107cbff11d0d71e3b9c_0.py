# <eval_with_key>.831 from /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/torch/fx/experimental/proxy_tensor.py:1580 in wrapped


def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1):
    view = torch.ops.aten.view.default(arg0_1, [-1, 5120]);  arg0_1 = None
    permute = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
    mm = torch.ops.aten.mm.default(view, permute);  view = permute = None
    alias = torch.ops.aten.alias.default(arg3_1);  arg3_1 = None
    fused_add_rms_norm = torch.ops.vllm_ir.fused_add_rms_norm.default(mm, arg4_1, alias, 1e-06);  mm = arg4_1 = alias = None
    getitem = fused_add_rms_norm[0]
    getitem_1 = fused_add_rms_norm[1];  fused_add_rms_norm = None
    permute_1 = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
    mm_1 = torch.ops.aten.mm.default(getitem, permute_1);  getitem = permute_1 = None
    slice_1 = torch.ops.aten.slice.Tensor(mm_1, 1, 0, 27648)
    convert_element_type_4 = torch.ops.prims.convert_element_type.default(slice_1, torch.float32);  slice_1 = None
    neg = torch.ops.aten.neg.default(convert_element_type_4)
    exp = torch.ops.aten.exp.default(neg);  neg = None
    add_18 = torch.ops.aten.add.Tensor(exp, 1);  exp = None
    div = torch.ops.aten.div.Tensor(convert_element_type_4, add_18);  convert_element_type_4 = add_18 = None
    convert_element_type_5 = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
    slice_2 = torch.ops.aten.slice.Tensor(mm_1, 1, 27648, 9223372036854775807);  mm_1 = None
    mul_16 = torch.ops.aten.mul.Tensor(convert_element_type_5, slice_2);  convert_element_type_5 = slice_2 = None
    permute_2 = torch.ops.aten.permute.default(arg6_1, [1, 0]);  arg6_1 = None
    mm_2 = torch.ops.aten.mm.default(mul_16, permute_2);  mul_16 = permute_2 = None
    alias_1 = torch.ops.aten.alias.default(arg7_1);  arg7_1 = None
    fused_add_rms_norm_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(mm_2, getitem_1, alias_1, 1e-06);  mm_2 = getitem_1 = alias_1 = None
    getitem_2 = fused_add_rms_norm_1[0];  fused_add_rms_norm_1 = None
    return (getitem_2,)
    