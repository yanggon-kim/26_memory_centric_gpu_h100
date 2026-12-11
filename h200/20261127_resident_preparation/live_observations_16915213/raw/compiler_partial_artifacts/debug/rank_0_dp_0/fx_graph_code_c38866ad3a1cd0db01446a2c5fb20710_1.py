# <eval_with_key>.183


def forward(self, key_77, s72 : torch.SymInt, value_25, synthetic_local_tmp_50_ : vllm_utils_torch_utils_LayerName, query_77, output_103):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_77, value_25, synthetic_local_tmp_50_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_77, key_77, value_25, output_103, synthetic_local_tmp_50_, kv_cache_dummy_dep = unified_kv_cache_update);  query_77 = key_77 = value_25 = output_103 = synthetic_local_tmp_50_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    