# <eval_with_key>.111


def forward(self, key_164, s72 : torch.SymInt, value_54, synthetic_local_tmp_108_ : vllm_utils_torch_utils_LayerName, query_164, output_219):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_164, value_54, synthetic_local_tmp_108_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_164, key_164, value_54, output_219, synthetic_local_tmp_108_, kv_cache_dummy_dep = unified_kv_cache_update);  query_164 = key_164 = value_54 = output_219 = synthetic_local_tmp_108_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    