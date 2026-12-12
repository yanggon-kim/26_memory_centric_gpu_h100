"""Actual PyTorch CPU hook lifecycle; run with CUDA_VISIBLE_DEVICES empty."""
import unittest
import torch
from torch import nn
from h200_native_semantic_ranges import ModuleRanges


class Attention(nn.Module):
    def __init__(self):
        super().__init__();self.qkv_proj=nn.Identity();self.attn=nn.Identity();self.o_proj=nn.Identity()
    def forward(self,x):return self.o_proj(self.attn(self.qkv_proj(x)))


class MLP(nn.Module):
    def __init__(self):super().__init__();self.gate_up_proj=nn.Identity();self.down_proj=nn.Identity()
    def forward(self,x):return self.down_proj(self.gate_up_proj(x))


class Layer(nn.Module):
    def __init__(self):super().__init__();self.self_attn=Attention();self.mlp=MLP()
    def forward(self,x):return self.mlp(self.self_attn(x))


class Body(nn.Module):
    def __init__(self):super().__init__();self.layers=nn.ModuleList([Layer() for _ in range(64)])
    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return x


class Model(nn.Module):
    def __init__(self):super().__init__();self.model=Body()
    def forward(self,x):return self.model(x)


class TorchLifecycle(unittest.TestCase):
    def test_original_tensor_and_actual_hooks_are_preserved(self):
        model=Model();stack=[];r=ModuleRanges(model,stack.append,stack.pop)
        r.activate(dict(request_id='CPU',role='producer',mode='metadata_control',trial=3))
        x=torch.ones(1);self.assertIs(model(x),x);r.activate(None);doc=r.finish()
        self.assertEqual(len(doc['events']),385);self.assertEqual(stack,[]);self.assertTrue(doc['hooks_removed'])
        self.assertTrue(all(e['status']=='closed' for e in doc['events']))
    def test_framework_always_call_unwinds_failed_prehook(self):
        model=Model();popped=[]
        def fail(label):raise RuntimeError('prehook failure')
        r=ModuleRanges(model,fail,lambda:popped.append(True));r.activate(dict(request_id='CPU',role='producer',mode='metadata_control',trial=3))
        with self.assertRaisesRegex(RuntimeError,'prehook failure'):model(torch.ones(1))
        doc=r.finish();self.assertEqual(doc['open_range_count'],0);self.assertEqual(popped,[]);self.assertEqual(doc['events'][0]['status'],'push_failed')
    def test_framework_always_call_unwinds_failed_module_forward(self):
        model=Model();stack=[];r=ModuleRanges(model,stack.append,stack.pop)
        def fail(*args):raise RuntimeError('forward failure')
        model.model.layers[0].self_attn.qkv_proj.forward=fail
        r.activate(dict(request_id='CPU',role='producer',mode='metadata_control',trial=3))
        with self.assertRaisesRegex(RuntimeError,'forward failure'):model(torch.ones(1))
        doc=r.finish();self.assertEqual(stack,[]);self.assertEqual(doc['open_range_count'],0);self.assertTrue(all(e['status']=='closed' for e in doc['events']))


if __name__=='__main__':unittest.main()
