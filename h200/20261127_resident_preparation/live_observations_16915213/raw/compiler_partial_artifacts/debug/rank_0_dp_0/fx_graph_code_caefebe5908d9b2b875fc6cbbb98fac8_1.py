# <eval_with_key>.177


def forward(self, key_68, s72 : torch.SymInt, value_22, synthetic_local_tmp_44_ : vllm_utils_torch_utils_LayerName, query_68, output_91):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_68, value_22, synthetic_local_tmp_44_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_68, key_68, value_22, output_91, synthetic_local_tmp_44_, kv_cache_dummy_dep = unified_kv_cache_update);  query_68 = key_68 = value_22 = output_91 = synthetic_local_tmp_44_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    