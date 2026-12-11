# <eval_with_key>.189


def forward(self, key_86, s72 : torch.SymInt, value_28, synthetic_local_tmp_56_ : vllm_utils_torch_utils_LayerName, query_86, output_115):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_86, value_28, synthetic_local_tmp_56_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_86, key_86, value_28, output_115, synthetic_local_tmp_56_, kv_cache_dummy_dep = unified_kv_cache_update);  query_86 = key_86 = value_28 = output_115 = synthetic_local_tmp_56_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    