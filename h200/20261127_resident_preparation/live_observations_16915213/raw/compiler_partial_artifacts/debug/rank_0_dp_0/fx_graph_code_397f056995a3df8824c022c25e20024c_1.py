# <eval_with_key>.133


def forward(self, key_2, s72 : torch.SymInt, value, synthetic_local_tmp_0_ : vllm_utils_torch_utils_LayerName, query_2, output_3):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_2, value, synthetic_local_tmp_0_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, synthetic_local_tmp_0_, kv_cache_dummy_dep = unified_kv_cache_update);  query_2 = key_2 = value = output_3 = synthetic_local_tmp_0_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    