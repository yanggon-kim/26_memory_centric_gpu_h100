# <eval_with_key>.153


def forward(self, key_32, s72 : torch.SymInt, value_10, synthetic_local_tmp_20_ : vllm_utils_torch_utils_LayerName, query_32, output_43):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_32, value_10, synthetic_local_tmp_20_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_32, key_32, value_10, output_43, synthetic_local_tmp_20_, kv_cache_dummy_dep = unified_kv_cache_update);  query_32 = key_32 = value_10 = output_43 = synthetic_local_tmp_20_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    