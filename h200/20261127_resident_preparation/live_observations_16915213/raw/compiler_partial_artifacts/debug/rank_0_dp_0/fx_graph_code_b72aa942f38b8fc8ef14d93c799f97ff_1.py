# <eval_with_key>.139


def forward(self, key_11, s72 : torch.SymInt, value_3, synthetic_local_tmp_6_ : vllm_utils_torch_utils_LayerName, query_11, output_15):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_11, value_3, synthetic_local_tmp_6_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_11, key_11, value_3, output_15, synthetic_local_tmp_6_, kv_cache_dummy_dep = unified_kv_cache_update);  query_11 = key_11 = value_3 = output_15 = synthetic_local_tmp_6_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    