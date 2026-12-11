# <eval_with_key>.299 from /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/torch/fx/experimental/proxy_tensor.py:1580 in wrapped


def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1):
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
    getitem_2 = fused_add_rms_norm_1[0]
    getitem_3 = fused_add_rms_norm_1[1];  fused_add_rms_norm_1 = None
    permute_3 = torch.ops.aten.permute.default(arg8_1, [1, 0]);  arg8_1 = None
    addmm = torch.ops.aten.addmm.default(arg9_1, getitem_2, permute_3);  arg9_1 = getitem_2 = permute_3 = None
    split_with_sizes = torch.ops.aten.split_with_sizes.default(addmm, [5120, 1024, 1024], -1);  addmm = None
    getitem_4 = split_with_sizes[0]
    getitem_5 = split_with_sizes[1]
    getitem_6 = split_with_sizes[2];  split_with_sizes = None
    index = torch.ops.aten.index.Tensor(arg11_1, [arg10_1]);  arg11_1 = arg10_1 = None
    split = torch.ops.aten.split.Tensor(index, 64, -1);  index = None
    getitem_7 = split[0]
    getitem_8 = split[1];  split = None
    view_1 = torch.ops.aten.view.default(getitem_4, [arg1_1, -1, 128]);  getitem_4 = None
    alias_2 = torch.ops.aten.alias.default(view_1);  view_1 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(getitem_7, -2)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(getitem_8, -2)
    split_1 = torch.ops.aten.split.Tensor(alias_2, 64, -1);  alias_2 = None
    getitem_9 = split_1[0]
    getitem_10 = split_1[1];  split_1 = None
    mul_54 = torch.ops.aten.mul.Tensor(getitem_9, unsqueeze)
    mul_57 = torch.ops.aten.mul.Tensor(getitem_10, unsqueeze_1)
    sub_28 = torch.ops.aten.sub.Tensor(mul_54, mul_57);  mul_54 = mul_57 = None
    mul_62 = torch.ops.aten.mul.Tensor(getitem_10, unsqueeze);  getitem_10 = unsqueeze = None
    mul_65 = torch.ops.aten.mul.Tensor(getitem_9, unsqueeze_1);  getitem_9 = unsqueeze_1 = None
    add_104 = torch.ops.aten.add.Tensor(mul_62, mul_65);  mul_62 = mul_65 = None
    cat = torch.ops.aten.cat.default([sub_28, add_104], -1);  sub_28 = add_104 = None
    clone = torch.ops.aten.clone.default(cat);  cat = None
    view_2 = torch.ops.aten.view.default(clone, [arg1_1, 5120]);  clone = None
    view_3 = torch.ops.aten.view.default(getitem_5, [arg1_1, -1, 128]);  getitem_5 = None
    alias_3 = torch.ops.aten.alias.default(view_3);  view_3 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(getitem_7, -2);  getitem_7 = None
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(getitem_8, -2);  getitem_8 = None
    split_2 = torch.ops.aten.split.Tensor(alias_3, 64, -1);  alias_3 = None
    getitem_11 = split_2[0]
    getitem_12 = split_2[1];  split_2 = None
    mul_93 = torch.ops.aten.mul.Tensor(getitem_11, unsqueeze_2)
    mul_96 = torch.ops.aten.mul.Tensor(getitem_12, unsqueeze_3)
    sub_45 = torch.ops.aten.sub.Tensor(mul_93, mul_96);  mul_93 = mul_96 = None
    mul_101 = torch.ops.aten.mul.Tensor(getitem_12, unsqueeze_2);  getitem_12 = unsqueeze_2 = None
    mul_104 = torch.ops.aten.mul.Tensor(getitem_11, unsqueeze_3);  getitem_11 = unsqueeze_3 = None
    add_166 = torch.ops.aten.add.Tensor(mul_101, mul_104);  mul_101 = mul_104 = None
    cat_1 = torch.ops.aten.cat.default([sub_45, add_166], -1);  sub_45 = add_166 = None
    clone_1 = torch.ops.aten.clone.default(cat_1);  cat_1 = None
    view_4 = torch.ops.aten.view.default(clone_1, [arg1_1, 1024]);  clone_1 = None
    empty = torch.ops.aten.empty.memory_format([arg1_1, 5120], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False);  arg1_1 = None
    view_5 = torch.ops.aten.view.default(view_2, [-1, 40, 128]);  view_2 = None
    view_6 = torch.ops.aten.view.default(empty, [-1, 40, 128]);  empty = None
    view_7 = torch.ops.aten.view.default(view_4, [-1, 8, 128]);  view_4 = None
    view_8 = torch.ops.aten.view.default(getitem_6, [-1, 8, 128]);  getitem_6 = None
    return (view_7, view_8, view_5, view_6, getitem_3)
    