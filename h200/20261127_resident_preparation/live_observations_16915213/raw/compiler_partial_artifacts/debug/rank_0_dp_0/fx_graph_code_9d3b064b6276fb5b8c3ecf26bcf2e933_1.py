# <eval_with_key>.233


def forward(self, key_152, s72 : torch.SymInt, value_50, synthetic_local_tmp_100_ : vllm_utils_torch_utils_LayerName, query_152, output_203):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_152, value_50, synthetic_local_tmp_100_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_152, key_152, value_50, output_203, synthetic_local_tmp_100_, kv_cache_dummy_dep = unified_kv_cache_update);  query_152 = key_152 = value_50 = output_203 = synthetic_local_tmp_100_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    