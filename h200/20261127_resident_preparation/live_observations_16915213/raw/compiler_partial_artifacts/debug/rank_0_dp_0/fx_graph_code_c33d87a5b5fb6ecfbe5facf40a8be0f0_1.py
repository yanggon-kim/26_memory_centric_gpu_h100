# <eval_with_key>.173


def forward(self, key_62, s72 : torch.SymInt, value_20, synthetic_local_tmp_40_ : vllm_utils_torch_utils_LayerName, query_62, output_83):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_62, value_20, synthetic_local_tmp_40_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_62, key_62, value_20, output_83, synthetic_local_tmp_40_, kv_cache_dummy_dep = unified_kv_cache_update);  query_62 = key_62 = value_20 = output_83 = synthetic_local_tmp_40_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    