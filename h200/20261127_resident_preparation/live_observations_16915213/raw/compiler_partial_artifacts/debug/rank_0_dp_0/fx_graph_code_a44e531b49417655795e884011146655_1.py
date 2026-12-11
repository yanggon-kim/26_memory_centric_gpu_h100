# <eval_with_key>.137


def forward(self, key_8, s72 : torch.SymInt, value_2, synthetic_local_tmp_4_ : vllm_utils_torch_utils_LayerName, query_8, output_11):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_8, value_2, synthetic_local_tmp_4_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_8, key_8, value_2, output_11, synthetic_local_tmp_4_, kv_cache_dummy_dep = unified_kv_cache_update);  query_8 = key_8 = value_2 = output_11 = synthetic_local_tmp_4_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    