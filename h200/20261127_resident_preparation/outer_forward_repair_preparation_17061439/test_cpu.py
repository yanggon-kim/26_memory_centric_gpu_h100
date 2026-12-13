"""Actual pinned decorator eager branch, actual Torch CPU hooks; no CUDA init."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import os
import sys
import unittest

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO/'scripts'))
import torch
assert not torch.cuda.is_initialized()
source = ROOT.parent/'finite_outer_hook_diagnosis_17061439/source/decorators.py'
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'dd7167637a478aeaea3f2410a727ddefc702bda1d9bf632831c2a8b4811ebb1e'
methods = [node for node in ast.walk(ast.parse(raw)) if isinstance(node, ast.FunctionDef) and node.name == '__call__' and any(isinstance(n, ast.Attribute) and n.attr == 'do_not_compile' for n in ast.walk(node))]
assert len(methods) == 1
future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
module = ast.fix_missing_locations(ast.Module(body=[future, methods[0]], type_ignores=[]))
namespace = {'torch':torch}
exec(compile(module, str(source), 'exec'), namespace)
actual_call = namespace['__call__']
spec = importlib.util.spec_from_file_location('prospective_finite', ROOT/'candidate/h200_finite_eager_semantics.py')
prospective = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prospective)
import h200_finite_eager_semantics as original

class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        for name in ['qkv_proj','attn','o_proj']:
            setattr(self.self_attn,name,torch.nn.Identity())
        self.mlp = torch.nn.Module()
        self.mlp.gate_up_proj = torch.nn.Identity()
        self.mlp.down_proj = torch.nn.Identity()
    def forward(self, value):
        for item in [self.self_attn.qkv_proj,self.self_attn.attn,self.self_attn.o_proj,self.mlp.gate_up_proj,self.mlp.down_proj]:
            value = item(value)
        return value

class Outer(torch.nn.Module):
    __call__ = actual_call
    def __init__(self):
        super().__init__()
        self.do_not_compile = True
        self.layers = torch.nn.ModuleList([Layer() for _ in range(64)])
        self.embed_tokens = torch.nn.Identity()
        self.fail = False
    def forward(self, value, *, flag=False):
        value = self.embed_tokens(value)
        for layer in self.layers:
            value = layer(value)
        if self.fail:
            raise ValueError('preserved failure')
        return value

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Outer()
        self.logits_processor = torch.nn.Identity()
    def forward(self, value, **kwargs):
        return self.logits_processor(self.model(value, **kwargs))

def descriptor(collector, role):
    return dict(role=role,request_ids=['a','b'],prompt_tokens=4096,generated_tokens=64,mode='finite_eager_payload_proof',protocol=collector.PROTOCOL)

class Cases(unittest.TestCase):
    def capture(self, implementation=prospective, role='producer', count=2, modify=None, throws=False):
        model=Model()
        if modify: modify(model)
        nesting=[]
        def pop():
            self.assertTrue(nesting)
            nesting.pop()
        ranges=implementation.FiniteRanges(model,nesting.append,pop)
        ranges.activate_capture(descriptor(implementation,role))
        value=torch.tensor([1.,2.])
        if throws:
            model.model.fail=True
            with self.assertRaisesRegex(ValueError,'preserved failure'):
                model(value)
        else:
            for _ in range(count): self.assertIs(model(value,flag=True),value)
        result=ranges.finish_capture()
        self.assertEqual(nesting,[])
        self.assertEqual(result['open_range_count'],0)
        self.assertTrue(result['hooks_removed'])
        return model,ranges,result
    def test_actual_pinned_call_reproduces_original_missing_outer(self):
        _,_,result=self.capture(original)
        gate=original.coverage(result,'producer')
        self.assertFalse(gate['all_expected_callbacks_observed'])
        self.assertEqual(gate['count_mismatches'],[dict(module='model',observed=0,expected=2)])
    def test_repair_producer_all_387_bindings_and_nesting(self):
        model,_,result=self.capture()
        self.assertTrue(prospective.coverage(result,'producer')['all_expected_callbacks_observed'])
        self.assertEqual(len(result['bindings']),387)
        self.assertTrue(result['outer_forward_restored'])
        self.assertNotIn('forward',model.model.__dict__)
        for event in result['events']:
            if event['layer'] is not None:
                parent=result['events'][event['parent']]
                if event['category']=='layer_other': self.assertEqual(parent['category'],'model_outer')
    def test_repair_consumer_126_calls(self):
        _,_,result=self.capture(role='consumer',count=126)
        self.assertTrue(prospective.coverage(result,'consumer')['all_expected_callbacks_observed'])
    def test_exception_balances_and_restores_without_hiding_failure(self):
        model,_,result=self.capture(throws=True)
        self.assertTrue(result['outer_forward_restored'])
        self.assertNotIn('forward',model.model.__dict__)
    def test_existing_instance_forward_restored_by_identity(self):
        previous=[]
        def modify(model):
            original_forward=model.model.forward
            model.model.forward=lambda *a,**k: original_forward(*a,**k)
            previous.append(model.model.forward)
        model,_,_=self.capture(modify=modify)
        self.assertIs(model.model.__dict__['forward'],previous[0])
    def test_unrelated_hooks_preserved(self):
        refs=[]
        def modify(model):
            refs.extend([model.model.register_forward_pre_hook(lambda m,a:None),model.model.register_forward_hook(lambda m,a,o:None)])
        model,_,_=self.capture(modify=modify)
        self.assertEqual(set(model.model._forward_pre_hooks),{refs[0].id})
        self.assertEqual(set(model.model._forward_hooks),{refs[1].id})
        for handle in refs: handle.remove()
    def test_non_eager_rejected_and_all_own_hooks_removed(self):
        model=Model();model.model.do_not_compile=False
        with self.assertRaisesRegex(AssertionError,'eager direct-forward'):
            prospective.FiniteRanges(model,lambda x:None,lambda:None)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))
        self.assertNotIn('forward',model.model.__dict__)
    def test_inactive_wrapper_preserves_object_and_finish_restores(self):
        model=Model();stack=[]
        ranges=prospective.FiniteRanges(model,stack.append,stack.pop)
        value=torch.tensor([3.])
        self.assertIs(model(value),value)
        result=ranges.finish_capture()
        self.assertEqual(result['events'],[])
        self.assertTrue(result['outer_forward_restored'])
    def test_cuda_never_initialized(self):
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Cases)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    (ROOT/'results/cpu_result.json').write_text(json.dumps(dict(status='passed' if result.wasSuccessful() else 'failed',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),torch=torch.__version__,CUDA_initialized=torch.cuda.is_initialized(),decorator_sha256=hashlib.sha256(raw).hexdigest(),actual_pinned_method_AST=True,activated=False,GPU_qualified=False),indent=2)+'\n')
    sys.exit(not result.wasSuccessful())
