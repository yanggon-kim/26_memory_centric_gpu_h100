# <eval_with_key>.760


def forward(self, output_223, s72 : torch.SymInt, l_self_modules_layers_modules_55_modules_self_attn_modules_o_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_55_modules_post_attention_layernorm_parameters_weight_ : torch.nn.parameter.Parameter, residual_109, l_self_modules_layers_modules_55_modules_mlp_modules_gate_up_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_55_modules_mlp_modules_down_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_56_modules_input_layernorm_parameters_weight_ : torch.nn.parameter.Parameter, l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_bias_ : torch.nn.parameter.Parameter, l_positions_ : torch.Tensor, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ : torch.Tensor):
    view = output_223.view(-1, 5120);  output_223 = None
    linear = torch._C._nn.linear(view, l_self_modules_layers_modules_55_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_55_modules_self_attn_modules_o_proj_parameters_weight_ = None
    _get_data_attr = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_55_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_55_modules_post_attention_layernorm_parameters_weight_ = None
    fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_109, _get_data_attr, 1e-06, None);  linear = residual_109 = _get_data_attr = None
    getitem = fused_add_rms_norm_maybe_inplace[0]
    getitem_1 = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None
    linear_1 = torch._C._nn.linear(getitem, l_self_modules_layers_modules_55_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_55_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
    getitem_2 = linear_1[(Ellipsis, slice(None, 27648, None))]
    silu = torch.nn.functional.silu(getitem_2);  getitem_2 = None
    getitem_3 = linear_1[(Ellipsis, slice(27648, None, None))];  linear_1 = None
    mul = silu * getitem_3;  silu = getitem_3 = None
    linear_2 = torch._C._nn.linear(mul, l_self_modules_layers_modules_55_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_55_modules_mlp_modules_down_proj_parameters_weight_ = None
    _get_data_attr_1 = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_56_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_56_modules_input_layernorm_parameters_weight_ = None
    fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
    getitem_4 = fused_add_rms_norm_maybe_inplace_1[0]
    getitem_5 = fused_add_rms_norm_maybe_inplace_1[1];  fused_add_rms_norm_maybe_inplace_1 = None
    linear_3 = torch._C._nn.linear(getitem_4, l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_bias_);  getitem_4 = l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_56_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
    split = linear_3.split([5120, 1024, 1024], dim = -1);  linear_3 = None
    getitem_6 = split[0]
    sym_size_int = torch.ops.aten.sym_size.int(getitem_6, 0)
    getitem_7 = split[1]
    sym_size_int_1 = torch.ops.aten.sym_size.int(getitem_7, 0)
    getitem_8 = split[2];  split = None
    flatten = l_positions_.flatten();  l_positions_ = None
    index_select = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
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
    