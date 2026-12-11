# <eval_with_key>.209


def forward(self, key_116, s72 : torch.SymInt, value_38, synthetic_local_tmp_76_ : vllm_utils_torch_utils_LayerName, query_116, output_155):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_116, value_38, synthetic_local_tmp_76_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_116, key_116, value_38, output_155, synthetic_local_tmp_76_, kv_cache_dummy_dep = unified_kv_cache_update);  query_116 = key_116 = value_38 = output_155 = synthetic_local_tmp_76_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    