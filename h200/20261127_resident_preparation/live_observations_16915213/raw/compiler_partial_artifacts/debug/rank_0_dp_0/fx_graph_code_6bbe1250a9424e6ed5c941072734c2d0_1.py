# <eval_with_key>.207


def forward(self, key_113, s72 : torch.SymInt, value_37, synthetic_local_tmp_74_ : vllm_utils_torch_utils_LayerName, query_113, output_151):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_113, value_37, synthetic_local_tmp_74_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_113, key_113, value_37, output_151, synthetic_local_tmp_74_, kv_cache_dummy_dep = unified_kv_cache_update);  query_113 = key_113 = value_37 = output_151 = synthetic_local_tmp_74_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    