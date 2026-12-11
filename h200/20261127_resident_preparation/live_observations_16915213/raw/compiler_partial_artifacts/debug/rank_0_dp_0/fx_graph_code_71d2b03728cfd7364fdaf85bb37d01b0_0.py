# <eval_with_key>.115


def forward(self, key_170, s72 : torch.SymInt, value_56, synthetic_local_tmp_112_ : vllm_utils_torch_utils_LayerName, query_170, output_227):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_170, value_56, synthetic_local_tmp_112_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_170, key_170, value_56, output_227, synthetic_local_tmp_112_, kv_cache_dummy_dep = unified_kv_cache_update);  query_170 = key_170 = value_56 = output_227 = synthetic_local_tmp_112_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    