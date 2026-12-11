# <eval_with_key>.149


def forward(self, key_26, s72 : torch.SymInt, value_8, synthetic_local_tmp_16_ : vllm_utils_torch_utils_LayerName, query_26, output_35):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_26, value_8, synthetic_local_tmp_16_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_26, key_26, value_8, output_35, synthetic_local_tmp_16_, kv_cache_dummy_dep = unified_kv_cache_update);  query_26 = key_26 = value_8 = output_35 = synthetic_local_tmp_16_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    