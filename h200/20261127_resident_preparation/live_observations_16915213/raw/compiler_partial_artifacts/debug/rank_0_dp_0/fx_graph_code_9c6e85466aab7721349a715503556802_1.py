# <eval_with_key>.199


def forward(self, key_101, s72 : torch.SymInt, value_33, synthetic_local_tmp_66_ : vllm_utils_torch_utils_LayerName, query_101, output_135):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_101, value_33, synthetic_local_tmp_66_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_101, key_101, value_33, output_135, synthetic_local_tmp_66_, kv_cache_dummy_dep = unified_kv_cache_update);  query_101 = key_101 = value_33 = output_135 = synthetic_local_tmp_66_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    