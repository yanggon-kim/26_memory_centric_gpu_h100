# <eval_with_key>.231


def forward(self, key_149, s72 : torch.SymInt, value_49, synthetic_local_tmp_98_ : vllm_utils_torch_utils_LayerName, query_149, output_199):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_149, value_49, synthetic_local_tmp_98_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_149, key_149, value_49, output_199, synthetic_local_tmp_98_, kv_cache_dummy_dep = unified_kv_cache_update);  query_149 = key_149 = value_49 = output_199 = synthetic_local_tmp_98_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    