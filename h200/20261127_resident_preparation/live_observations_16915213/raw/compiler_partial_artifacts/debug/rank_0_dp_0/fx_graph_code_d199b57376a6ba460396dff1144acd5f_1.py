# <eval_with_key>.225


def forward(self, key_140, s72 : torch.SymInt, value_46, synthetic_local_tmp_92_ : vllm_utils_torch_utils_LayerName, query_140, output_187):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_140, value_46, synthetic_local_tmp_92_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_140, key_140, value_46, output_187, synthetic_local_tmp_92_, kv_cache_dummy_dep = unified_kv_cache_update);  query_140 = key_140 = value_46 = output_187 = synthetic_local_tmp_92_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    