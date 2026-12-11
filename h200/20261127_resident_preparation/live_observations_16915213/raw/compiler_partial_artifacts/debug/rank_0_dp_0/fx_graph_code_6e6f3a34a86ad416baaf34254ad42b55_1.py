# <eval_with_key>.193


def forward(self, key_92, s72 : torch.SymInt, value_30, synthetic_local_tmp_60_ : vllm_utils_torch_utils_LayerName, query_92, output_123):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_92, value_30, synthetic_local_tmp_60_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_92, key_92, value_30, output_123, synthetic_local_tmp_60_, kv_cache_dummy_dep = unified_kv_cache_update);  query_92 = key_92 = value_30 = output_123 = synthetic_local_tmp_60_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    