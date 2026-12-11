# <eval_with_key>.125


def forward(self, key_185, s72 : torch.SymInt, value_61, synthetic_local_tmp_122_ : vllm_utils_torch_utils_LayerName, query_185, output_247):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_185, value_61, synthetic_local_tmp_122_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_185, key_185, value_61, output_247, synthetic_local_tmp_122_, kv_cache_dummy_dep = unified_kv_cache_update);  query_185 = key_185 = value_61 = output_247 = synthetic_local_tmp_122_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    