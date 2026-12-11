# <eval_with_key>.191


def forward(self, key_89, s72 : torch.SymInt, value_29, synthetic_local_tmp_58_ : vllm_utils_torch_utils_LayerName, query_89, output_119):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_89, value_29, synthetic_local_tmp_58_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_89, key_89, value_29, output_119, synthetic_local_tmp_58_, kv_cache_dummy_dep = unified_kv_cache_update);  query_89 = key_89 = value_29 = output_119 = synthetic_local_tmp_58_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    