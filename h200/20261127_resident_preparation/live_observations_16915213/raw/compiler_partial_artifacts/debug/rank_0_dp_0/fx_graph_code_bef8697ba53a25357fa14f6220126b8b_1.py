# <eval_with_key>.223


def forward(self, key_137, s72 : torch.SymInt, value_45, synthetic_local_tmp_90_ : vllm_utils_torch_utils_LayerName, query_137, output_183):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_137, value_45, synthetic_local_tmp_90_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_137, key_137, value_45, output_183, synthetic_local_tmp_90_, kv_cache_dummy_dep = unified_kv_cache_update);  query_137 = key_137 = value_45 = output_183 = synthetic_local_tmp_90_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    