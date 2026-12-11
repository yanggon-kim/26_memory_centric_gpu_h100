# <eval_with_key>.179


def forward(self, key_71, s72 : torch.SymInt, value_23, synthetic_local_tmp_46_ : vllm_utils_torch_utils_LayerName, query_71, output_95):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_71, value_23, synthetic_local_tmp_46_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_71, key_71, value_23, output_95, synthetic_local_tmp_46_, kv_cache_dummy_dep = unified_kv_cache_update);  query_71 = key_71 = value_23 = output_95 = synthetic_local_tmp_46_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    