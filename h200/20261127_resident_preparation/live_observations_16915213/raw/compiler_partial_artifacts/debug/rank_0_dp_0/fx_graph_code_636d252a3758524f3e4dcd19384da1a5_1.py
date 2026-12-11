# <eval_with_key>.151


def forward(self, key_29, s72 : torch.SymInt, value_9, synthetic_local_tmp_18_ : vllm_utils_torch_utils_LayerName, query_29, output_39):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_29, value_9, synthetic_local_tmp_18_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_29, key_29, value_9, output_39, synthetic_local_tmp_18_, kv_cache_dummy_dep = unified_kv_cache_update);  query_29 = key_29 = value_9 = output_39 = synthetic_local_tmp_18_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    