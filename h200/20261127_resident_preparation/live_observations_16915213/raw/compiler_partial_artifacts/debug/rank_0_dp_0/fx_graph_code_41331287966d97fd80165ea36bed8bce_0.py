# <eval_with_key>.834 from /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/torch/fx/experimental/proxy_tensor.py:1580 in wrapped


def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1):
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
    pow_tensor_scalar = torch.ops.aten.pow.Tensor_Scalar(add_tensor, 2)
    mean_dim = torch.ops.aten.mean.dim(pow_tensor_scalar, [-1], True);  pow_tensor_scalar = None
    add_tensor_1 = torch.ops.aten.add.Tensor(mean_dim, 1e-06);  mean_dim = None
    rsqrt_default = torch.ops.aten.rsqrt.default(add_tensor_1);  add_tensor_1 = None
    mul_tensor = torch.ops.aten.mul.Tensor(add_tensor, rsqrt_default);  add_tensor = rsqrt_default = None
    convert_element_type_default_3 = torch.ops.prims.convert_element_type.default(mul_tensor, torch.bfloat16);  mul_tensor = None
    mul_tensor_1 = torch.ops.aten.mul.Tensor(convert_element_type_default_3, arg7_1);  convert_element_type_default_3 = arg7_1 = None
    return (mul_tensor_1,)
    