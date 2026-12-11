# <eval_with_key>.716


def forward(self, p_0, s72 : torch.SymInt, p_1 : vllm_model_executor_parameter_ModelWeightParameter, p_2 : torch.nn.parameter.Parameter, p_3, p_4 : vllm_model_executor_parameter_ModelWeightParameter, p_5 : vllm_model_executor_parameter_ModelWeightParameter, p_6 : torch.nn.parameter.Parameter, p_7 : vllm_model_executor_parameter_ModelWeightParameter, p_8 : torch.nn.parameter.Parameter, p_9 : torch.Tensor, p_10 : torch.Tensor):
    view = p_0.view(-1, 5120);  p_0 = None
    linear = torch._C._nn.linear(view, p_1, None);  view = p_1 = None
    _get_data_attr = torch._C._autograd._get_data_attr(p_2);  p_2 = None
    fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.default(linear, p_3, _get_data_attr, 1e-06, None);  linear = p_3 = _get_data_attr = None
    getitem = fused_add_rms_norm_maybe_inplace[0]
    getitem_1 = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None
    linear_1 = torch._C._nn.linear(getitem, p_4, None);  getitem = p_4 = None
    getitem_2 = linear_1[(Ellipsis, slice(None, 27648, None))]
    silu = torch.nn.functional.silu(getitem_2);  getitem_2 = None
    getitem_3 = linear_1[(Ellipsis, slice(27648, None, None))];  linear_1 = None
    mul = silu * getitem_3;  silu = getitem_3 = None
    linear_2 = torch._C._nn.linear(mul, p_5, None);  mul = p_5 = None
    _get_data_attr_1 = torch._C._autograd._get_data_attr(p_6);  p_6 = None
    fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.default(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
    getitem_4 = fused_add_rms_norm_maybe_inplace_1[0]
    getitem_5 = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None
    linear_3 = torch._C._nn.linear(getitem_4, p_7, p_8);  getitem_4 = p_7 = p_8 = None
    split = linear_3.split([5120, 1024, 1024], dim = -1);  linear_3 = None
    getitem_6 = split[0]
    sym_size_int = torch.ops.aten.sym_size.int(getitem_6, 0)
    getitem_7 = split[1]
    sym_size_int_1 = torch.ops.aten.sym_size.int(getitem_7, 0)
    getitem_8 = split[2];  split = None
    flatten = p_9.flatten();  p_9 = None
    index_select = p_10.index_select(0, flatten);  p_10 = flatten = None
    chunk = index_select.chunk(2, dim = -1);  index_select = None
    getitem_9 = chunk[0]
    getitem_10 = chunk[1];  chunk = None
    view_1 = getitem_6.view(s72, -1, 128);  getitem_6 = None
    getitem_11 = view_1[(Ellipsis, slice(None, 128, None))]
    getitem_12 = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
    unsqueeze = getitem_9.unsqueeze(-2)
    to = unsqueeze.to(torch.bfloat16);  unsqueeze = None
    unsqueeze_1 = getitem_10.unsqueeze(-2)
    to_1 = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
    chunk_1 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
    getitem_13 = chunk_1[0]
    getitem_14 = chunk_1[1];  chunk_1 = None
    mul_1 = getitem_13 * to
    mul_2 = getitem_14 * to_1
    sub = mul_1 - mul_2;  mul_1 = mul_2 = None
    mul_3 = getitem_14 * to;  getitem_14 = to = None
    mul_4 = getitem_13 * to_1;  getitem_13 = to_1 = None
    add = mul_3 + mul_4;  mul_3 = mul_4 = None
    cat = torch.cat((sub, add), dim = -1);  sub = add = None
    cat_1 = torch.cat((cat, getitem_12), dim = -1);  cat = getitem_12 = None
    reshape = cat_1.reshape(sym_size_int, 5120);  cat_1 = sym_size_int = None
    view_2 = getitem_7.view(s72, -1, 128);  getitem_7 = None
    getitem_15 = view_2[(Ellipsis, slice(None, 128, None))]
    getitem_16 = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
    unsqueeze_2 = getitem_9.unsqueeze(-2);  getitem_9 = None
    to_2 = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
    unsqueeze_3 = getitem_10.unsqueeze(-2);  getitem_10 = None
    to_3 = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
    chunk_2 = torch.chunk(getitem_15, 2, dim = -1);  getitem_15 = None
    getitem_17 = chunk_2[0]
    getitem_18 = chunk_2[1];  chunk_2 = None
    mul_5 = getitem_17 * to_2
    mul_6 = getitem_18 * to_3
    sub_1 = mul_5 - mul_6;  mul_5 = mul_6 = None
    mul_7 = getitem_18 * to_2;  getitem_18 = to_2 = None
    mul_8 = getitem_17 * to_3;  getitem_17 = to_3 = None
    add_1 = mul_7 + mul_8;  mul_7 = mul_8 = None
    cat_2 = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None
    cat_3 = torch.cat((cat_2, getitem_16), dim = -1);  cat_2 = getitem_16 = None
    reshape_1 = cat_3.reshape(sym_size_int_1, 1024);  cat_3 = sym_size_int_1 = None
    size = torch.Size([s72, 5120]);  s72 = None
    empty = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None
    view_3 = reshape.view(-1, 40, 128);  reshape = None
    view_4 = empty.view(-1, 40, 128);  empty = None
    view_5 = reshape_1.view(-1, 8, 128);  reshape_1 = None
    view_6 = getitem_8.view(-1, 8, 128);  getitem_8 = None
    return (view_5, view_6, view_3, view_4, getitem_5)
    