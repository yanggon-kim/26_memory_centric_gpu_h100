# <eval_with_key>.143


def forward(self, key_17, s72 : torch.SymInt, value_5, synthetic_local_tmp_10_ : vllm_utils_torch_utils_LayerName, query_17, output_23):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_17, value_5, synthetic_local_tmp_10_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_17, key_17, value_5, output_23, synthetic_local_tmp_10_, kv_cache_dummy_dep = unified_kv_cache_update);  query_17 = key_17 = value_5 = output_23 = synthetic_local_tmp_10_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    