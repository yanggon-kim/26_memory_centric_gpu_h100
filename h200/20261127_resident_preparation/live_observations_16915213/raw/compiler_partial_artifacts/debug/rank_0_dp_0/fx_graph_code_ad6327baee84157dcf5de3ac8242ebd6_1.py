# <eval_with_key>.229


def forward(self, key_146, s72 : torch.SymInt, value_48, synthetic_local_tmp_96_ : vllm_utils_torch_utils_LayerName, query_146, output_195):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_146, value_48, synthetic_local_tmp_96_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_146, key_146, value_48, output_195, synthetic_local_tmp_96_, kv_cache_dummy_dep = unified_kv_cache_update);  query_146 = key_146 = value_48 = output_195 = synthetic_local_tmp_96_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    