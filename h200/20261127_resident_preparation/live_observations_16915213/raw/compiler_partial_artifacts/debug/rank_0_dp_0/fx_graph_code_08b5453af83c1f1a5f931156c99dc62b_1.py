# <eval_with_key>.147


def forward(self, key_23, s72 : torch.SymInt, value_7, synthetic_local_tmp_14_ : vllm_utils_torch_utils_LayerName, query_23, output_31):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_23, value_7, synthetic_local_tmp_14_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_23, key_23, value_7, output_31, synthetic_local_tmp_14_, kv_cache_dummy_dep = unified_kv_cache_update);  query_23 = key_23 = value_7 = output_31 = synthetic_local_tmp_14_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    