# <eval_with_key>.213


def forward(self, key_122, s72 : torch.SymInt, value_40, synthetic_local_tmp_80_ : vllm_utils_torch_utils_LayerName, query_122, output_163):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_122, value_40, synthetic_local_tmp_80_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_122, key_122, value_40, output_163, synthetic_local_tmp_80_, kv_cache_dummy_dep = unified_kv_cache_update);  query_122 = key_122 = value_40 = output_163 = synthetic_local_tmp_80_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    