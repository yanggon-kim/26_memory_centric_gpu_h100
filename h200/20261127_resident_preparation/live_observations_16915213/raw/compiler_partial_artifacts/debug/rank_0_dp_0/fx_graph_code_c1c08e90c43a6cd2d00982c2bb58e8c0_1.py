# <eval_with_key>.171


def forward(self, key_59, s72 : torch.SymInt, value_19, synthetic_local_tmp_38_ : vllm_utils_torch_utils_LayerName, query_59, output_79):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_59, value_19, synthetic_local_tmp_38_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_59, key_59, value_19, output_79, synthetic_local_tmp_38_, kv_cache_dummy_dep = unified_kv_cache_update);  query_59 = key_59 = value_19 = output_79 = synthetic_local_tmp_38_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    