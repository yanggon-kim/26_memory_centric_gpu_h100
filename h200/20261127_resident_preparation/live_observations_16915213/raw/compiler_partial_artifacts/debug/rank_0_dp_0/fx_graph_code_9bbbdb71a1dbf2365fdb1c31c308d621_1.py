# <eval_with_key>.266


def forward(self, p_0 : torch.Tensor, s72 : torch.SymInt, p_1 : torch.nn.parameter.Parameter, p_2 : torch.nn.parameter.Parameter, p_3 : vllm_model_executor_parameter_ModelWeightParameter, p_4 : torch.nn.parameter.Parameter, p_5 : torch.Tensor, p_6 : torch.Tensor):
    long = p_0.long();  p_0 = None
    embedding = torch.nn.functional.embedding(long, p_1);  long = p_1 = None
    _get_data_attr = torch._C._autograd._get_data_attr(p_2);  p_2 = None
    rms_norm_default = torch.ops.vllm_ir.rms_norm.default(embedding, _get_data_attr, 1e-06, None);  _get_data_attr = None
    linear = torch._C._nn.linear(rms_norm_default, p_3, p_4);  rms_norm_default = p_3 = p_4 = None
    split = linear.split([5120, 1024, 1024], dim = -1);  linear = None
    getitem = split[0]
    sym_size_int = torch.ops.aten.sym_size.int(getitem, 0)
    getitem_1 = split[1]
    sym_size_int_1 = torch.ops.aten.sym_size.int(getitem_1, 0)
    getitem_2 = split[2];  split = None
    flatten = p_5.flatten();  p_5 = None
    index_select = p_6.index_select(0, flatten);  p_6 = flatten = None
    chunk = index_select.chunk(2, dim = -1);  index_select = None
    getitem_3 = chunk[0]
    getitem_4 = chunk[1];  chunk = None
    view = getitem.view(s72, -1, 128);  getitem = None
    getitem_5 = view[(Ellipsis, slice(None, 128, None))]
    getitem_6 = view[(Ellipsis, slice(128, None, None))];  view = None
    unsqueeze = getitem_3.unsqueeze(-2)
    to = unsqueeze.to(torch.bfloat16);  unsqueeze = None
    unsqueeze_1 = getitem_4.unsqueeze(-2)
    to_1 = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
    chunk_1 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
    getitem_7 = chunk_1[0]
    getitem_8 = chunk_1[1];  chunk_1 = None
    mul = getitem_7 * to
    mul_1 = getitem_8 * to_1
    sub = mul - mul_1;  mul = mul_1 = None
    mul_2 = getitem_8 * to;  getitem_8 = to = None
    mul_3 = getitem_7 * to_1;  getitem_7 = to_1 = None
    add = mul_2 + mul_3;  mul_2 = mul_3 = None
    cat = torch.cat((sub, add), dim = -1);  sub = add = None
    cat_1 = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
    reshape = cat_1.reshape(sym_size_int, 5120);  cat_1 = sym_size_int = None
    view_1 = getitem_1.view(s72, -1, 128);  getitem_1 = None
    getitem_9 = view_1[(Ellipsis, slice(None, 128, None))]
    getitem_10 = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
    unsqueeze_2 = getitem_3.unsqueeze(-2);  getitem_3 = None
    to_2 = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
    unsqueeze_3 = getitem_4.unsqueeze(-2);  getitem_4 = None
    to_3 = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
    chunk_2 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
    getitem_11 = chunk_2[0]
    getitem_12 = chunk_2[1];  chunk_2 = None
    mul_4 = getitem_11 * to_2
    mul_5 = getitem_12 * to_3
    sub_1 = mul_4 - mul_5;  mul_4 = mul_5 = None
    mul_6 = getitem_12 * to_2;  getitem_12 = to_2 = None
    mul_7 = getitem_11 * to_3;  getitem_11 = to_3 = None
    add_1 = mul_6 + mul_7;  mul_6 = mul_7 = None
    cat_2 = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None
    cat_3 = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
    reshape_1 = cat_3.reshape(sym_size_int_1, 1024);  cat_3 = sym_size_int_1 = None
    size = torch.Size([s72, 5120]);  s72 = None
    empty = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None
    view_2 = reshape.view(-1, 40, 128);  reshape = None
    view_3 = empty.view(-1, 40, 128);  empty = None
    view_4 = reshape_1.view(-1, 8, 128);  reshape_1 = None
    view_5 = getitem_2.view(-1, 8, 128);  getitem_2 = None
    return (view_4, view_5, view_2, view_3, embedding)
    