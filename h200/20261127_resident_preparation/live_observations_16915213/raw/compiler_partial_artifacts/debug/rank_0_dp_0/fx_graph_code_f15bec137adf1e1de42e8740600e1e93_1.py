# <eval_with_key>.205


def forward(self, key_110, s72 : torch.SymInt, value_36, synthetic_local_tmp_72_ : vllm_utils_torch_utils_LayerName, query_110, output_147):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_110, value_36, synthetic_local_tmp_72_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_110, key_110, value_36, output_147, synthetic_local_tmp_72_, kv_cache_dummy_dep = unified_kv_cache_update);  query_110 = key_110 = value_36 = output_147 = synthetic_local_tmp_72_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    