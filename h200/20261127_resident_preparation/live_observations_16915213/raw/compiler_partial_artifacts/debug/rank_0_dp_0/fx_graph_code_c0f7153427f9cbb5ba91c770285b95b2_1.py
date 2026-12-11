# <eval_with_key>.257


def forward(self, key_188, s72 : torch.SymInt, value_62, synthetic_local_tmp_124_ : vllm_utils_torch_utils_LayerName, query_188, output_251):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_188, value_62, synthetic_local_tmp_124_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_188, key_188, value_62, output_251, synthetic_local_tmp_124_, kv_cache_dummy_dep = unified_kv_cache_update);  query_188 = key_188 = value_62 = output_251 = synthetic_local_tmp_124_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    