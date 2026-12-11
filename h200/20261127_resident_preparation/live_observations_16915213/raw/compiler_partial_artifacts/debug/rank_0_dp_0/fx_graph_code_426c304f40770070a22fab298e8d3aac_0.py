# <eval_with_key>.824


def forward(self, output_255, s72 : torch.SymInt, l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_ : torch.nn.parameter.Parameter, residual_125, l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_ : vllm_model_executor_parameter_ModelWeightParameter, l_self_modules_norm_parameters_weight_ : torch.nn.parameter.Parameter):
    view = output_255.view(-1, 5120);  output_255 = None
    linear = torch._C._nn.linear(view, l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_63_modules_self_attn_modules_o_proj_parameters_weight_ = None
    _get_data_attr = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_63_modules_post_attention_layernorm_parameters_weight_ = None
    fused_add_rms_norm_maybe_inplace = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear, residual_125, _get_data_attr, 1e-06, None);  linear = residual_125 = _get_data_attr = None
    getitem = fused_add_rms_norm_maybe_inplace[0]
    getitem_1 = fused_add_rms_norm_maybe_inplace[1];  fused_add_rms_norm_maybe_inplace = None
    linear_1 = torch._C._nn.linear(getitem, l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  getitem = l_self_modules_layers_modules_63_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
    getitem_2 = linear_1[(Ellipsis, slice(None, 27648, None))]
    silu = torch.nn.functional.silu(getitem_2);  getitem_2 = None
    getitem_3 = linear_1[(Ellipsis, slice(27648, None, None))];  linear_1 = None
    mul = silu * getitem_3;  silu = getitem_3 = None
    linear_2 = torch._C._nn.linear(mul, l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_63_modules_mlp_modules_down_proj_parameters_weight_ = None
    _get_data_attr_1 = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None
    fused_add_rms_norm_maybe_inplace_1 = torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace(linear_2, getitem_1, _get_data_attr_1, 1e-06, None);  linear_2 = getitem_1 = _get_data_attr_1 = None
    getitem_4 = fused_add_rms_norm_maybe_inplace_1[0];  fused_add_rms_norm_maybe_inplace_1 = None
    return [getitem_4]
    