# <eval_with_key>.117


def forward(self, key_173, s72 : torch.SymInt, value_57, synthetic_local_tmp_114_ : vllm_utils_torch_utils_LayerName, query_173, output_231):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_173, value_57, synthetic_local_tmp_114_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_173, key_173, value_57, output_231, synthetic_local_tmp_114_, kv_cache_dummy_dep = unified_kv_cache_update);  query_173 = key_173 = value_57 = output_231 = synthetic_local_tmp_114_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    