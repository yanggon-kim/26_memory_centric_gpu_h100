# <eval_with_key>.161


def forward(self, key_44, s72 : torch.SymInt, value_14, synthetic_local_tmp_28_ : vllm_utils_torch_utils_LayerName, query_44, output_59):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_44, value_14, synthetic_local_tmp_28_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_44, key_44, value_14, output_59, synthetic_local_tmp_28_, kv_cache_dummy_dep = unified_kv_cache_update);  query_44 = key_44 = value_14 = output_59 = synthetic_local_tmp_28_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    