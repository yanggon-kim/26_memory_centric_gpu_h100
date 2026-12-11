# <eval_with_key>.145


def forward(self, key_20, s72 : torch.SymInt, value_6, synthetic_local_tmp_12_ : vllm_utils_torch_utils_LayerName, query_20, output_27):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_20, value_6, synthetic_local_tmp_12_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_20, key_20, value_6, output_27, synthetic_local_tmp_12_, kv_cache_dummy_dep = unified_kv_cache_update);  query_20 = key_20 = value_6 = output_27 = synthetic_local_tmp_12_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    