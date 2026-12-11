# <eval_with_key>.141


def forward(self, key_14, s72 : torch.SymInt, value_4, synthetic_local_tmp_8_ : vllm_utils_torch_utils_LayerName, query_14, output_19):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_14, value_4, synthetic_local_tmp_8_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_14, key_14, value_4, output_19, synthetic_local_tmp_8_, kv_cache_dummy_dep = unified_kv_cache_update);  query_14 = key_14 = value_4 = output_19 = synthetic_local_tmp_8_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    