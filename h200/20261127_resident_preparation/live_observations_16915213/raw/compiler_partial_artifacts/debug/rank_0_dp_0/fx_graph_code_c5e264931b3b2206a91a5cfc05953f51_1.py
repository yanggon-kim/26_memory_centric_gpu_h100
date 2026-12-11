# <eval_with_key>.195


def forward(self, key_95, s72 : torch.SymInt, value_31, synthetic_local_tmp_62_ : vllm_utils_torch_utils_LayerName, query_95, output_127):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_95, value_31, synthetic_local_tmp_62_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_95, key_95, value_31, output_127, synthetic_local_tmp_62_, kv_cache_dummy_dep = unified_kv_cache_update);  query_95 = key_95 = value_31 = output_127 = synthetic_local_tmp_62_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    