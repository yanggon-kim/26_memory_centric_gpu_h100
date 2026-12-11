# <eval_with_key>.302 from /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/torch/fx/experimental/proxy_tensor.py:1580 in wrapped


def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1):
    view = torch.ops.aten.reshape.default(arg0_1, [-1, 5120]);  arg0_1 = None
    permute = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
    mm = torch.ops.aten.mm.default(view, permute);  view = permute = None
    convert_element_type_default_4 = torch.ops.prims.convert_element_type.default(mm, torch.float32);  mm = None
    convert_element_type_default_5 = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
    add_tensor_2 = torch.ops.aten.add.Tensor(convert_element_type_default_4, convert_element_type_default_5);  convert_element_type_default_4 = convert_element_type_default_5 = None
    convert_element_type_default_6 = torch.ops.prims.convert_element_type.default(add_tensor_2, torch.bfloat16)
    pow_tensor_scalar_1 = torch.ops.aten.pow.Tensor_Scalar(add_tensor_2, 2)
    mean_dim_1 = torch.ops.aten.mean.dim(pow_tensor_scalar_1, [-1], True);  pow_tensor_scalar_1 = None
    add_tensor_3 = torch.ops.aten.add.Tensor(mean_dim_1, 1e-06);  mean_dim_1 = None
    rsqrt_default_1 = torch.ops.aten.rsqrt.default(add_tensor_3);  add_tensor_3 = None
    mul_tensor_2 = torch.ops.aten.mul.Tensor(add_tensor_2, rsqrt_default_1);  add_tensor_2 = rsqrt_default_1 = None
    convert_element_type_default_7 = torch.ops.prims.convert_element_type.default(mul_tensor_2, torch.bfloat16);  mul_tensor_2 = None
    mul_tensor_3 = torch.ops.aten.mul.Tensor(convert_element_type_default_7, arg3_1);  convert_element_type_default_7 = arg3_1 = None
    permute_1 = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
    mm_1 = torch.ops.aten.mm.default(mul_tensor_3, permute_1);  mul_tensor_3 = permute_1 = None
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
    convert_element_type_default = torch.ops.prims.convert_element_type.default(mm_2, torch.float32);  mm_2 = None
    convert_element_type_default_1 = torch.ops.prims.convert_element_type.default(convert_element_type_default_6, torch.float32);  convert_element_type_default_6 = None
    add_tensor = torch.ops.aten.add.Tensor(convert_element_type_default, convert_element_type_default_1);  convert_element_type_default = convert_element_type_default_1 = None
    convert_element_type_default_2 = torch.ops.prims.convert_element_type.default(add_tensor, torch.bfloat16)
    pow_tensor_scalar = torch.ops.aten.pow.Tensor_Scalar(add_tensor, 2)
    mean_dim = torch.ops.aten.mean.dim(pow_tensor_scalar, [-1], True);  pow_tensor_scalar = None
    add_tensor_1 = torch.ops.aten.add.Tensor(mean_dim, 1e-06);  mean_dim = None
    rsqrt_default = torch.ops.aten.rsqrt.default(add_tensor_1);  add_tensor_1 = None
    mul_tensor = torch.ops.aten.mul.Tensor(add_tensor, rsqrt_default);  add_tensor = rsqrt_default = None
    convert_element_type_default_3 = torch.ops.prims.convert_element_type.default(mul_tensor, torch.bfloat16);  mul_tensor = None
    mul_tensor_1 = torch.ops.aten.mul.Tensor(convert_element_type_default_3, arg7_1);  convert_element_type_default_3 = arg7_1 = None
    permute_3 = torch.ops.aten.permute.default(arg8_1, [1, 0]);  arg8_1 = None
    addmm = torch.ops.aten.addmm.default(arg9_1, mul_tensor_1, permute_3);  arg9_1 = mul_tensor_1 = permute_3 = None
    split_with_sizes = torch.ops.aten.split_with_sizes.default(addmm, [5120, 1024, 1024], -1);  addmm = None
    getitem_4 = split_with_sizes[0]
    getitem_5 = split_with_sizes[1]
    getitem_6 = split_with_sizes[2];  split_with_sizes = None
    index = torch.ops.aten.index.Tensor(arg11_1, [arg10_1]);  arg11_1 = arg10_1 = None
    split = torch.ops.aten.split.Tensor(index, 64, -1);  index = None
    getitem_7 = split[0]
    getitem_8 = split[1];  split = None
    view_1 = torch.ops.aten.reshape.default(getitem_4, [arg1_1, -1, 128]);  getitem_4 = None
    split_1 = torch.ops.aten.split.Tensor(view_1, 64, -1);  view_1 = None
    getitem_9 = split_1[0]
    getitem_10 = split_1[1];  split_1 = None
    view_3 = torch.ops.aten.reshape.default(getitem_5, [arg1_1, -1, 128]);  getitem_5 = None
    split_2 = torch.ops.aten.split.Tensor(view_3, 64, -1);  view_3 = None
    getitem_11 = split_2[0]
    getitem_12 = split_2[1];  split_2 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(getitem_7, -2)
    mul_93 = torch.ops.aten.mul.Tensor(getitem_11, unsqueeze_2)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(getitem_8, -2)
    mul_96 = torch.ops.aten.mul.Tensor(getitem_12, unsqueeze_3)
    sub_45 = torch.ops.aten.sub.Tensor(mul_93, mul_96);  mul_93 = mul_96 = None
    mul_101 = torch.ops.aten.mul.Tensor(getitem_12, unsqueeze_2);  getitem_12 = unsqueeze_2 = None
    mul_104 = torch.ops.aten.mul.Tensor(getitem_11, unsqueeze_3);  getitem_11 = unsqueeze_3 = None
    add_166 = torch.ops.aten.add.Tensor(mul_101, mul_104);  mul_101 = mul_104 = None
    cat_1 = torch.ops.aten.cat.default([sub_45, add_166], -1);  sub_45 = add_166 = None
    view_8 = torch.ops.aten.reshape.default(getitem_6, [-1, 8, 128]);  getitem_6 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(getitem_7, -2);  getitem_7 = None
    mul_54 = torch.ops.aten.mul.Tensor(getitem_9, unsqueeze)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(getitem_8, -2);  getitem_8 = None
    mul_57 = torch.ops.aten.mul.Tensor(getitem_10, unsqueeze_1)
    sub_28 = torch.ops.aten.sub.Tensor(mul_54, mul_57);  mul_54 = mul_57 = None
    mul_62 = torch.ops.aten.mul.Tensor(getitem_10, unsqueeze);  getitem_10 = unsqueeze = None
    mul_65 = torch.ops.aten.mul.Tensor(getitem_9, unsqueeze_1);  getitem_9 = unsqueeze_1 = None
    add_104 = torch.ops.aten.add.Tensor(mul_62, mul_65);  mul_62 = mul_65 = None
    cat = torch.ops.aten.cat.default([sub_28, add_104], -1);  sub_28 = add_104 = None
    empty = torch.ops.aten.empty.memory_format([arg1_1, 5120], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False);  arg1_1 = None
    view_6 = torch.ops.aten.reshape.default(empty, [-1, 40, 128]);  empty = None
    return (cat_1, view_8, cat, view_6, convert_element_type_default_2)
    