# <eval_with_key>.155


def forward(self, key_35, s72 : torch.SymInt, value_11, synthetic_local_tmp_22_ : vllm_utils_torch_utils_LayerName, query_35, output_47):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_35, value_11, synthetic_local_tmp_22_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_35, key_35, value_11, output_47, synthetic_local_tmp_22_, kv_cache_dummy_dep = unified_kv_cache_update);  query_35 = key_35 = value_11 = output_47 = synthetic_local_tmp_22_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    