# <eval_with_key>.135


def forward(self, key_5, s72 : torch.SymInt, value_1, synthetic_local_tmp_2_ : vllm_utils_torch_utils_LayerName, query_5, output_7):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_5, value_1, synthetic_local_tmp_2_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, synthetic_local_tmp_2_, kv_cache_dummy_dep = unified_kv_cache_update);  query_5 = key_5 = value_1 = output_7 = synthetic_local_tmp_2_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    