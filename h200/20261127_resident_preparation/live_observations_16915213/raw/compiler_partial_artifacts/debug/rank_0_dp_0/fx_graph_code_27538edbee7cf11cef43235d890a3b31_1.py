# <eval_with_key>.169


def forward(self, key_56, s72 : torch.SymInt, value_18, synthetic_local_tmp_36_ : vllm_utils_torch_utils_LayerName, query_56, output_75):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_56, value_18, synthetic_local_tmp_36_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_56, key_56, value_18, output_75, synthetic_local_tmp_36_, kv_cache_dummy_dep = unified_kv_cache_update);  query_56 = key_56 = value_18 = output_75 = synthetic_local_tmp_36_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    