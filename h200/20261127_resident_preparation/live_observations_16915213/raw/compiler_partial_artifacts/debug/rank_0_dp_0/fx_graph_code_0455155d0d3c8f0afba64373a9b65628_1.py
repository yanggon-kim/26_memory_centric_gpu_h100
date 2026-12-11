# <eval_with_key>.253


def forward(self, key_182, s72 : torch.SymInt, value_60, synthetic_local_tmp_120_ : vllm_utils_torch_utils_LayerName, query_182, output_243):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_182, value_60, synthetic_local_tmp_120_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_182, key_182, value_60, output_243, synthetic_local_tmp_120_, kv_cache_dummy_dep = unified_kv_cache_update);  query_182 = key_182 = value_60 = output_243 = synthetic_local_tmp_120_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    