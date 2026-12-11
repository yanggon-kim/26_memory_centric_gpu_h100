# <eval_with_key>.159


def forward(self, key_41, s72 : torch.SymInt, value_13, synthetic_local_tmp_26_ : vllm_utils_torch_utils_LayerName, query_41, output_55):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_41, value_13, synthetic_local_tmp_26_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_41, key_41, value_13, output_55, synthetic_local_tmp_26_, kv_cache_dummy_dep = unified_kv_cache_update);  query_41 = key_41 = value_13 = output_55 = synthetic_local_tmp_26_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    