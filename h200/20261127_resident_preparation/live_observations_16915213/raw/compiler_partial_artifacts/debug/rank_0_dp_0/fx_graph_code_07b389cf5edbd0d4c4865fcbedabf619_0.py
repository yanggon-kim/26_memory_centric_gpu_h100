# <eval_with_key>.109


def forward(self, key_161, s72 : torch.SymInt, value_53, synthetic_local_tmp_106_ : vllm_utils_torch_utils_LayerName, query_161, output_215):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_161, value_53, synthetic_local_tmp_106_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_161, key_161, value_53, output_215, synthetic_local_tmp_106_, kv_cache_dummy_dep = unified_kv_cache_update);  query_161 = key_161 = value_53 = output_215 = synthetic_local_tmp_106_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    