# <eval_with_key>.121


def forward(self, key_179, s72 : torch.SymInt, value_59, synthetic_local_tmp_118_ : vllm_utils_torch_utils_LayerName, query_179, output_239):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_179, value_59, synthetic_local_tmp_118_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_179, key_179, value_59, output_239, synthetic_local_tmp_118_, kv_cache_dummy_dep = unified_kv_cache_update);  query_179 = key_179 = value_59 = output_239 = synthetic_local_tmp_118_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    