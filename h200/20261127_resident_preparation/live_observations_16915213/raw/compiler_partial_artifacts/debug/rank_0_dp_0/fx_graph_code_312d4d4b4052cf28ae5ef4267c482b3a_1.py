# <eval_with_key>.235


def forward(self, key_155, s72 : torch.SymInt, value_51, synthetic_local_tmp_102_ : vllm_utils_torch_utils_LayerName, query_155, output_207):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_155, value_51, synthetic_local_tmp_102_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_155, key_155, value_51, output_207, synthetic_local_tmp_102_, kv_cache_dummy_dep = unified_kv_cache_update);  query_155 = key_155 = value_51 = output_207 = synthetic_local_tmp_102_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    