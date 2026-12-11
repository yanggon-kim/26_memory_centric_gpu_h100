# <eval_with_key>.211


def forward(self, key_119, s72 : torch.SymInt, value_39, synthetic_local_tmp_78_ : vllm_utils_torch_utils_LayerName, query_119, output_159):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_119, value_39, synthetic_local_tmp_78_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_119, key_119, value_39, output_159, synthetic_local_tmp_78_, kv_cache_dummy_dep = unified_kv_cache_update);  query_119 = key_119 = value_39 = output_159 = synthetic_local_tmp_78_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    