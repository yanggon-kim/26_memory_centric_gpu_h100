# <eval_with_key>.113


def forward(self, key_167, s72 : torch.SymInt, value_55, synthetic_local_tmp_110_ : vllm_utils_torch_utils_LayerName, query_167, output_223):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_167, value_55, synthetic_local_tmp_110_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_167, key_167, value_55, output_223, synthetic_local_tmp_110_, kv_cache_dummy_dep = unified_kv_cache_update);  query_167 = key_167 = value_55 = output_223 = synthetic_local_tmp_110_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    