# <eval_with_key>.217


def forward(self, key_128, s72 : torch.SymInt, value_42, synthetic_local_tmp_84_ : vllm_utils_torch_utils_LayerName, query_128, output_171):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_128, value_42, synthetic_local_tmp_84_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_128, key_128, value_42, output_171, synthetic_local_tmp_84_, kv_cache_dummy_dep = unified_kv_cache_update);  query_128 = key_128 = value_42 = output_171 = synthetic_local_tmp_84_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    