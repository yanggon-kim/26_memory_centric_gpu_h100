# <eval_with_key>.215


def forward(self, key_125, s72 : torch.SymInt, value_41, synthetic_local_tmp_82_ : vllm_utils_torch_utils_LayerName, query_125, output_167):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_125, value_41, synthetic_local_tmp_82_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_125, key_125, value_41, output_167, synthetic_local_tmp_82_, kv_cache_dummy_dep = unified_kv_cache_update);  query_125 = key_125 = value_41 = output_167 = synthetic_local_tmp_82_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    