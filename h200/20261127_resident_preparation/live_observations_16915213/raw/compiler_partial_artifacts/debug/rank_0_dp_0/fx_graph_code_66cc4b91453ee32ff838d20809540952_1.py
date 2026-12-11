# <eval_with_key>.187


def forward(self, key_83, s72 : torch.SymInt, value_27, synthetic_local_tmp_54_ : vllm_utils_torch_utils_LayerName, query_83, output_111):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_83, value_27, synthetic_local_tmp_54_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_83, key_83, value_27, output_111, synthetic_local_tmp_54_, kv_cache_dummy_dep = unified_kv_cache_update);  query_83 = key_83 = value_27 = output_111 = synthetic_local_tmp_54_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    