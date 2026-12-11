# <eval_with_key>.185


def forward(self, key_80, s72 : torch.SymInt, value_26, synthetic_local_tmp_52_ : vllm_utils_torch_utils_LayerName, query_80, output_107):
    unified_kv_cache_update = torch.ops.vllm.unified_kv_cache_update(key_80, value_26, synthetic_local_tmp_52_)
    unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_80, key_80, value_26, output_107, synthetic_local_tmp_52_, kv_cache_dummy_dep = unified_kv_cache_update);  query_80 = key_80 = value_26 = output_107 = synthetic_local_tmp_52_ = unified_kv_cache_update = unified_attention_with_output = None
    return ()
    