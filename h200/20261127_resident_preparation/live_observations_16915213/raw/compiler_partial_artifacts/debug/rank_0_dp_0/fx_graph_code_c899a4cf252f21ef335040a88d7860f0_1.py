# <eval_with_key>.227


def forward(self, key_143, s72 : torch.SymInt, value_47, synthetic_local_tmp_94_ : vllm_utils_torch_utils_LayerName, query_143, output_191):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_143, value_47, synthetic_local_tmp_94_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_143, key_143, value_47, output_191, synthetic_local_tmp_94_, kv_cache_dummy_dep = unified_kv_cache_update);  query_143 = key_143 = value_47 = output_191 = synthetic_local_tmp_94_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    