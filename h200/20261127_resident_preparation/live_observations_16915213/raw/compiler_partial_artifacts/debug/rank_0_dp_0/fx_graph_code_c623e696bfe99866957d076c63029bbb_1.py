# <eval_with_key>.219


def forward(self, key_131, s72 : torch.SymInt, value_43, synthetic_local_tmp_86_ : vllm_utils_torch_utils_LayerName, query_131, output_175):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_131, value_43, synthetic_local_tmp_86_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_131, key_131, value_43, output_175, synthetic_local_tmp_86_, kv_cache_dummy_dep = unified_kv_cache_update);  query_131 = key_131 = value_43 = output_175 = synthetic_local_tmp_86_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    