# <eval_with_key>.237


def forward(self, key_158, s72 : torch.SymInt, value_52, synthetic_local_tmp_104_ : vllm_utils_torch_utils_LayerName, query_158, output_211):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_158, value_52, synthetic_local_tmp_104_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_158, key_158, value_52, output_211, synthetic_local_tmp_104_, kv_cache_dummy_dep = unified_kv_cache_update);  query_158 = key_158 = value_52 = output_211 = synthetic_local_tmp_104_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    