# <eval_with_key>.119


def forward(self, key_176, s72 : torch.SymInt, value_58, synthetic_local_tmp_116_ : vllm_utils_torch_utils_LayerName, query_176, output_235):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_176, value_58, synthetic_local_tmp_116_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_176, key_176, value_58, output_235, synthetic_local_tmp_116_, kv_cache_dummy_dep = unified_kv_cache_update);  query_176 = key_176 = value_58 = output_235 = synthetic_local_tmp_116_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    