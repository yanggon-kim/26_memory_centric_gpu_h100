# <eval_with_key>.272 from /tmp/h200_assets_3449576_16915213_d7hnsybd/runtime/lib/python3.10/site-packages/torch/fx/experimental/proxy_tensor.py:1580 in wrapped


def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1):
    convert_element_type = torch.ops.prims.convert_element_type.default(arg0_1, torch.int64);  arg0_1 = None
    embedding = torch.ops.aten.embedding.default(arg2_1, convert_element_type);  arg2_1 = convert_element_type = None
    convert_element_type_default = torch.ops.prims.convert_element_type.default(embedding, torch.float32)
    pow_tensor_scalar = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_default, 2)
    mean_dim = torch.ops.aten.mean.dim(pow_tensor_scalar, [-1], True);  pow_tensor_scalar = None
    add_tensor = torch.ops.aten.add.Tensor(mean_dim, 1e-06);  mean_dim = None
    rsqrt_default = torch.ops.aten.rsqrt.default(add_tensor);  add_tensor = None
    mul_tensor = torch.ops.aten.mul.Tensor(convert_element_type_default, rsqrt_default);  convert_element_type_default = rsqrt_default = None
    convert_element_type_default_1 = torch.ops.prims.convert_element_type.default(mul_tensor, torch.bfloat16);  mul_tensor = None
    mul_tensor_1 = torch.ops.aten.mul.Tensor(convert_element_type_default_1, arg3_1);  convert_element_type_default_1 = arg3_1 = None
    permute = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
    addmm = torch.ops.aten.addmm.default(arg5_1, mul_tensor_1, permute);  arg5_1 = mul_tensor_1 = permute = None
    split_with_sizes = torch.ops.aten.split_with_sizes.default(addmm, [5120, 1024, 1024], -1);  addmm = None
    getitem = split_with_sizes[0]
    getitem_1 = split_with_sizes[1]
    getitem_2 = split_with_sizes[2];  split_with_sizes = None
    index = torch.ops.aten.index.Tensor(arg7_1, [arg6_1]);  arg7_1 = arg6_1 = None
    split = torch.ops.aten.split.Tensor(index, 64, -1);  index = None
    getitem_3 = split[0]
    getitem_4 = split[1];  split = None
    view = torch.ops.aten.reshape.default(getitem, [arg1_1, -1, 128]);  getitem = None
    split_1 = torch.ops.aten.split.Tensor(view, 64, -1);  view = None
    getitem_5 = split_1[0]
    getitem_6 = split_1[1];  split_1 = None
    view_2 = torch.ops.aten.reshape.default(getitem_1, [arg1_1, -1, 128]);  getitem_1 = None
    split_2 = torch.ops.aten.split.Tensor(view_2, 64, -1);  view_2 = None
    getitem_7 = split_2[0]
    getitem_8 = split_2[1];  split_2 = None
    unsqueeze_2 = torch.ops.aten.unsqueeze.default(getitem_3, -2)
    mul_71 = torch.ops.aten.mul.Tensor(getitem_7, unsqueeze_2)
    unsqueeze_3 = torch.ops.aten.unsqueeze.default(getitem_4, -2)
    mul_74 = torch.ops.aten.mul.Tensor(getitem_8, unsqueeze_3)
    sub_36 = torch.ops.aten.sub.Tensor(mul_71, mul_74);  mul_71 = mul_74 = None
    mul_79 = torch.ops.aten.mul.Tensor(getitem_8, unsqueeze_2);  getitem_8 = unsqueeze_2 = None
    mul_82 = torch.ops.aten.mul.Tensor(getitem_7, unsqueeze_3);  getitem_7 = unsqueeze_3 = None
    add_137 = torch.ops.aten.add.Tensor(mul_79, mul_82);  mul_79 = mul_82 = None
    cat_1 = torch.ops.aten.cat.default([sub_36, add_137], -1);  sub_36 = add_137 = None
    view_7 = torch.ops.aten.reshape.default(getitem_2, [-1, 8, 128]);  getitem_2 = None
    unsqueeze = torch.ops.aten.unsqueeze.default(getitem_3, -2);  getitem_3 = None
    mul_32 = torch.ops.aten.mul.Tensor(getitem_5, unsqueeze)
    unsqueeze_1 = torch.ops.aten.unsqueeze.default(getitem_4, -2);  getitem_4 = None
    mul_35 = torch.ops.aten.mul.Tensor(getitem_6, unsqueeze_1)
    sub_19 = torch.ops.aten.sub.Tensor(mul_32, mul_35);  mul_32 = mul_35 = None
    mul_40 = torch.ops.aten.mul.Tensor(getitem_6, unsqueeze);  getitem_6 = unsqueeze = None
    mul_43 = torch.ops.aten.mul.Tensor(getitem_5, unsqueeze_1);  getitem_5 = unsqueeze_1 = None
    add_75 = torch.ops.aten.add.Tensor(mul_40, mul_43);  mul_40 = mul_43 = None
    cat = torch.ops.aten.cat.default([sub_19, add_75], -1);  sub_19 = add_75 = None
    empty = torch.ops.aten.empty.memory_format([arg1_1, 5120], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False);  arg1_1 = None
    view_5 = torch.ops.aten.reshape.default(empty, [-1, 40, 128]);  empty = None
    return (cat_1, view_7, cat, view_5, embedding)
    