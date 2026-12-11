# <eval_with_key>.163


def forward(self, key_47, s72 : torch.SymInt, value_15, synthetic_local_tmp_30_ : vllm_utils_torch_utils_LayerName, query_47, output_63):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_47, value_15, synthetic_local_tmp_30_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_47, key_47, value_15, output_63, synthetic_local_tmp_30_, kv_cache_dummy_dep = unified_kv_cache_update);  query_47 = key_47 = value_15 = output_63 = synthetic_local_tmp_30_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    