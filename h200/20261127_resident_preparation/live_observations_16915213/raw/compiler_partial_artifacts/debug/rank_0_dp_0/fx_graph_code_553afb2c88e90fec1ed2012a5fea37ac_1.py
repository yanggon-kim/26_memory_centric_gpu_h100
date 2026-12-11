# <eval_with_key>.175


def forward(self, key_65, s72 : torch.SymInt, value_21, synthetic_local_tmp_42_ : vllm_utils_torch_utils_LayerName, query_65, output_87):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_65, value_21, synthetic_local_tmp_42_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_65, key_65, value_21, output_87, synthetic_local_tmp_42_, kv_cache_dummy_dep = unified_kv_cache_update);  query_65 = key_65 = value_21 = output_87 = synthetic_local_tmp_42_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    