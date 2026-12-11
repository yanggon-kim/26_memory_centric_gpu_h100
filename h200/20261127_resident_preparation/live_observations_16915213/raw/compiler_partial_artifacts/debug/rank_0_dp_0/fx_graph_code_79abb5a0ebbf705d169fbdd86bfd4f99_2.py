# <eval_with_key>.829


def forward(self, p_0, s72 : torch.SymInt, p_1 : vllm_model_executor_parameter_ModelWeightParameter, p_2 : torch.nn.parameter.Parameter, p_3, p_4 : vllm_model_executor_parameter_ModelWeightParameter, p_5 : vllm_model_executor_parameter_ModelWeightParameter, p_6 : torch.nn.parameter.Parameter):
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
    getitem_4 = fused_add_rms_norm_maybe_inplace_1[0];  fused_add_rms_norm_maybe_inplace_1 = None
    return [getitem_4]
    