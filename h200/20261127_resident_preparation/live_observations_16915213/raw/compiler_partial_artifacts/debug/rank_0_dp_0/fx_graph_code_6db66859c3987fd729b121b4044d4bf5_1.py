# <eval_with_key>.197


def forward(self, key_98, s72 : torch.SymInt, value_32, synthetic_local_tmp_64_ : vllm_utils_torch_utils_LayerName, query_98, output_131):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_98, value_32, synthetic_local_tmp_64_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_98, key_98, value_32, output_131, synthetic_local_tmp_64_, kv_cache_dummy_dep = unified_kv_cache_update);  query_98 = key_98 = value_32 = output_131 = synthetic_local_tmp_64_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    