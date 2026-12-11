# <eval_with_key>.181


def forward(self, key_74, s72 : torch.SymInt, value_24, synthetic_local_tmp_48_ : vllm_utils_torch_utils_LayerName, query_74, output_99):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_74, value_24, synthetic_local_tmp_48_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_74, key_74, value_24, output_99, synthetic_local_tmp_48_, kv_cache_dummy_dep = unified_kv_cache_update);  query_74 = key_74 = value_24 = output_99 = synthetic_local_tmp_48_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    