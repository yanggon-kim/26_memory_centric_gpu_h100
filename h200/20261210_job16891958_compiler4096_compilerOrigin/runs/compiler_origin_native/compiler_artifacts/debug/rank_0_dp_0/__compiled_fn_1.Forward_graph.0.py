from __future__ import annotations
import torch
from torch import device
class GraphModule(torch.nn.Module):
    def forward(self, arg0_1: "i32[s72]", arg1_1: "Sym(s72)", arg2_1: "bf16[152064, 5120]", arg3_1: "bf16[5120]", arg4_1: "bf16[7168, 5120]", arg5_1: "bf16[7168]", arg6_1: "i64[s72]", arg7_1: "bf16[32768, 128]"):
        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:484 in forward, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
        convert_element_type: "i64[s72]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.int64);  arg0_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:78 in embedding, code: return F.embedding(input_, layer.weight)
        embedding: "bf16[s72, 5120]" = torch.ops.aten.embedding.default(arg2_1, convert_element_type);  arg2_1 = convert_element_type = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:91 in forward_native, code: self.weight.data if self.pass_weight else None,
        alias: "bf16[5120]" = torch.ops.aten.alias.default(arg3_1);  arg3_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/ir/op.py:366 in __call__, code: return self.torch_op(*args, **kwargs)
        rms_norm: "bf16[s72, 5120]" = torch.ops.vllm_ir.rms_norm.default(embedding, alias, 1e-06);  alias = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        permute: "bf16[5120, 7168]" = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        addmm: "bf16[s72, 7168]" = torch.ops.aten.addmm.default(arg5_1, rms_norm, permute);  arg5_1 = rms_norm = permute = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:215 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        split_with_sizes = torch.ops.aten.split_with_sizes.default(addmm, [5120, 1024, 1024], -1);  addmm = None
        getitem: "bf16[s72, 5120]" = split_with_sizes[0]
        getitem_1: "bf16[s72, 1024]" = split_with_sizes[1]
        getitem_2: "bf16[s72, 1024]" = split_with_sizes[2];  split_with_sizes = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:152 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
        index: "bf16[s72, 128]" = torch.ops.aten.index.Tensor(arg7_1, [arg6_1]);  arg7_1 = arg6_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:153 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
        split = torch.ops.aten.split.Tensor(index, 64, -1);  index = None
        getitem_3: "bf16[s72, 64]" = split[0]
        getitem_4: "bf16[s72, 64]" = split[1];  split = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:156 in forward_static, code: query = query.view(num_tokens, -1, head_size)
        view: "bf16[s72, 40, 128]" = torch.ops.aten.view.default(getitem, [arg1_1, -1, 128]);  getitem = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:157 in forward_static, code: query_rot = query[..., :rotary_dim]
        alias_1: "bf16[s72, 40, 128]" = torch.ops.aten.alias.default(view);  view = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
        unsqueeze: "bf16[s72, 1, 64]" = torch.ops.aten.unsqueeze.default(getitem_3, -2)

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:165 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
        unsqueeze_1: "bf16[s72, 1, 64]" = torch.ops.aten.unsqueeze.default(getitem_4, -2)

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:168 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
        split_1 = torch.ops.aten.split.Tensor(alias_1, 64, -1);  alias_1 = None
        getitem_5: "bf16[s72, 40, 64]" = split_1[0]
        getitem_6: "bf16[s72, 40, 64]" = split_1[1];  split_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: o1 = x1 * cos - x2 * sin
        mul_32: "bf16[s72, 40, 64]" = torch.ops.aten.mul.Tensor(getitem_5, unsqueeze)
        mul_35: "bf16[s72, 40, 64]" = torch.ops.aten.mul.Tensor(getitem_6, unsqueeze_1)
        sub_19: "bf16[s72, 40, 64]" = torch.ops.aten.sub.Tensor(mul_32, mul_35);  mul_32 = mul_35 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:174 in forward_static, code: o2 = x2 * cos + x1 * sin
        mul_40: "bf16[s72, 40, 64]" = torch.ops.aten.mul.Tensor(getitem_6, unsqueeze);  getitem_6 = unsqueeze = None
        mul_43: "bf16[s72, 40, 64]" = torch.ops.aten.mul.Tensor(getitem_5, unsqueeze_1);  getitem_5 = unsqueeze_1 = None
        add_75: "bf16[s72, 40, 64]" = torch.ops.aten.add.Tensor(mul_40, mul_43);  mul_40 = mul_43 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:177 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
        cat: "bf16[s72, 40, 128]" = torch.ops.aten.cat.default([sub_19, add_75], -1);  sub_19 = add_75 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:165 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
        clone: "bf16[s72, 40, 128]" = torch.ops.aten.clone.default(cat);  cat = None
        view_1: "bf16[s72, 5120]" = torch.ops.aten.view.default(clone, [arg1_1, 5120]);  clone = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:170 in forward_static, code: key = key.view(num_tokens, -1, head_size)
        view_2: "bf16[s72, 8, 128]" = torch.ops.aten.view.default(getitem_1, [arg1_1, -1, 128]);  getitem_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:171 in forward_static, code: key_rot = key[..., :rotary_dim]
        alias_2: "bf16[s72, 8, 128]" = torch.ops.aten.alias.default(view_2);  view_2 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
        unsqueeze_2: "bf16[s72, 1, 64]" = torch.ops.aten.unsqueeze.default(getitem_3, -2);  getitem_3 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:165 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
        unsqueeze_3: "bf16[s72, 1, 64]" = torch.ops.aten.unsqueeze.default(getitem_4, -2);  getitem_4 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:168 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
        split_2 = torch.ops.aten.split.Tensor(alias_2, 64, -1);  alias_2 = None
        getitem_7: "bf16[s72, 8, 64]" = split_2[0]
        getitem_8: "bf16[s72, 8, 64]" = split_2[1];  split_2 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: o1 = x1 * cos - x2 * sin
        mul_71: "bf16[s72, 8, 64]" = torch.ops.aten.mul.Tensor(getitem_7, unsqueeze_2)
        mul_74: "bf16[s72, 8, 64]" = torch.ops.aten.mul.Tensor(getitem_8, unsqueeze_3)
        sub_36: "bf16[s72, 8, 64]" = torch.ops.aten.sub.Tensor(mul_71, mul_74);  mul_71 = mul_74 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:174 in forward_static, code: o2 = x2 * cos + x1 * sin
        mul_79: "bf16[s72, 8, 64]" = torch.ops.aten.mul.Tensor(getitem_8, unsqueeze_2);  getitem_8 = unsqueeze_2 = None
        mul_82: "bf16[s72, 8, 64]" = torch.ops.aten.mul.Tensor(getitem_7, unsqueeze_3);  getitem_7 = unsqueeze_3 = None
        add_137: "bf16[s72, 8, 64]" = torch.ops.aten.add.Tensor(mul_79, mul_82);  mul_79 = mul_82 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:177 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
        cat_1: "bf16[s72, 8, 128]" = torch.ops.aten.cat.default([sub_36, add_137], -1);  sub_36 = add_137 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:179 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
        clone_1: "bf16[s72, 8, 128]" = torch.ops.aten.clone.default(cat_1);  cat_1 = None
        view_3: "bf16[s72, 1024]" = torch.ops.aten.view.default(clone_1, [arg1_1, 1024]);  clone_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:478 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
        empty: "bf16[s72, 5120]" = torch.ops.aten.empty.memory_format([arg1_1, 5120], dtype = torch.bfloat16, device = device(type='cuda', index=0), pin_memory = False);  arg1_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:483 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
        view_4: "bf16[s72, 40, 128]" = torch.ops.aten.view.default(view_1, [-1, 40, 128]);  view_1 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:484 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
        view_5: "bf16[s72, 40, 128]" = torch.ops.aten.view.default(empty, [-1, 40, 128]);  empty = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:486 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
        view_6: "bf16[s72, 8, 128]" = torch.ops.aten.view.default(view_3, [-1, 8, 128]);  view_3 = None

        # File: /tmp/h200_assets_3449576_16891958_opdei1w2/runtime/lib/python3.10/site-packages/vllm/model_executor/layers/attention/attention.py:488 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
        view_7: "bf16[s72, 8, 128]" = torch.ops.aten.view.default(getitem_2, [-1, 8, 128]);  getitem_2 = None
        return (view_6, view_7, view_4, view_5, embedding)
