# <eval_with_key>.157


def forward(self, key_38, s72 : torch.SymInt, value_12, synthetic_local_tmp_24_ : vllm_utils_torch_utils_LayerName, query_38, output_51):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_38, value_12, synthetic_local_tmp_24_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_38, key_38, value_12, output_51, synthetic_local_tmp_24_, kv_cache_dummy_dep = unified_kv_cache_update);  query_38 = key_38 = value_12 = output_51 = synthetic_local_tmp_24_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    