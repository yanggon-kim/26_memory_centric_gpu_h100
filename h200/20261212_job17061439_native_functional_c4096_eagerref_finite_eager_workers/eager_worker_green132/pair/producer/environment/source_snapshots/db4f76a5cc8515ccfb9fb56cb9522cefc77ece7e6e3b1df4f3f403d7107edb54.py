"""CPU tests for actual module callback accounting and conservative attribution."""
import copy
import threading
import unittest
from h200_native_semantic_ranges import ModuleRanges,CATEGORIES,PROTOCOL
from h200_native_semantic_analysis import associate


class Handle:
    def __init__(self,items,callback):self.items=items;self.callback=callback
    def remove(self):self.items.remove(self.callback)


class Module:
    def __init__(self):self.before=[];self.after=[]
    def register_forward_pre_hook(self,callback):
        self.before.append(callback);return Handle(self.before,callback)
    def register_forward_hook(self,callback,always_call=False):
        assert always_call
        self.after.append(callback);return Handle(self.after,callback)
    def call(self,body=lambda:None):
        try:
            for callback in self.before:callback(self,())
            return body()
        finally:
            for callback in self.after:callback(self,(),None)


class Model:
    def __init__(self):
        self.modules={f'model.layers.{layer}'+('.'+suffix if suffix else ''):Module()
            for layer in range(64) for suffix in CATEGORIES}
    def named_modules(self):return self.modules.items()


class Ranges(unittest.TestCase):
    def setup_ranges(self,push=None):
        model=Model();stack=[]
        ranges=ModuleRanges(model,push or stack.append,stack.pop)
        self.addCleanup(ranges.finish)
        return model,ranges,stack
    def activate(self,ranges):ranges.activate(dict(request_id='request',role='producer',mode='metadata_control',trial=3))
    def test_exact_map_and_inactive_calls(self):
        m,r,s=self.setup_ranges();m.modules['model.layers.0'].call()
        self.assertEqual(len(r.bindings),384);self.assertEqual(r.events,[]);self.assertEqual(s,[])
    def test_missing_or_wrong_module_map_rejected_before_hooks(self):
        m=Model();del m.modules['model.layers.63.self_attn.attn']
        with self.assertRaisesRegex(AssertionError,'complete exact'):ModuleRanges(m,lambda x:None,lambda:None)
        self.assertTrue(all(not v.before and not v.after for v in m.modules.values()))
    def test_nested_calls_and_exception_unwind(self):
        m,r,s=self.setup_ranges();self.activate(r)
        def fail():raise RuntimeError('forward failed')
        with self.assertRaisesRegex(RuntimeError,'forward failed'):
            m.modules['model.layers.0'].call(lambda:m.modules['model.layers.0.self_attn.qkv_proj'].call(fail))
        self.assertEqual(s,[]);self.assertEqual([e['parent'] for e in r.events],[None,0]);self.assertTrue(all(e['status']=='closed' for e in r.events))
        r.activate(None);doc=r.finish();self.assertTrue(doc['hooks_removed']);self.assertTrue(all(not v.before and not v.after for v in m.modules.values()))
    def test_request_change_rejected_while_module_open(self):
        m,r,_=self.setup_ranges();self.activate(r)
        def inner():
            with self.assertRaisesRegex(AssertionError,'open module'):r.activate(None)
        m.modules['model.layers.0'].call(inner)
    def test_push_failure_is_retained_without_false_pop(self):
        def fail(label):raise RuntimeError('push failed')
        m,r,s=self.setup_ranges(push=fail);self.activate(r)
        with self.assertRaisesRegex(RuntimeError,'push failed'):m.modules['model.layers.0'].call()
        self.assertEqual(s,[]);self.assertEqual(r.events[0]['status'],'push_failed');self.assertEqual(r.finish()['open_range_count'],0)
    def test_thread_nesting_is_independent(self):
        m,r,s=self.setup_ranges();self.activate(r);barrier=threading.Barrier(2);errors=[]
        def body(layer):
            try:m.modules[f'model.layers.{layer}'].call(lambda:barrier.wait(timeout=3))
            except BaseException as e:errors.append(e)
        threads=[threading.Thread(target=body,args=(l,)) for l in (0,1)]
        for t in threads:t.start()
        for t in threads:t.join(timeout=5)
        self.assertFalse(errors);self.assertTrue(all(not t.is_alive() for t in threads));self.assertTrue(all(e['parent'] is None and e['status']=='closed' for e in r.events))
    def fixture(self):
        m,r,_=self.setup_ranges();self.activate(r);m.modules['model.layers.0'].call(lambda:m.modules['model.layers.0.self_attn.qkv_proj'].call());r.activate(None);doc=r.finish()
        ranges=[dict(label=e['label'],globalTid=1,start=0 if e['parent'] is None else 10,end=100 if e['parent'] is None else 30) for e in doc['events']]
        kernels=[dict(event_rowid=i,start=200+i*20,end=210+i*20,launch_API=dict(globalTid=1,start=a,end=a+1),innermost_connector_NVTX=connector) for i,a,connector in [(1,15,None),(2,40,None),(3,120,None),(4,15,'h200_connector/send')]]
        return dict(selected_kernels=kernels),doc,ranges
    def test_innermost_module_connector_overlap_and_unmatched_retained(self):
        timeline,doc,ranges=self.fixture();r=associate(timeline,doc,ranges,'producer','request')
        self.assertEqual([a['category'] for a in r['assignments']],['qkv_linear','layer_other','unattributed','connector_scope'])
        self.assertEqual(r['unattributed_kernel_rowids'],[3]);self.assertTrue(r['assignments'][-1]['module_and_connector_overlap']);self.assertFalse(r['complete_semantic_launch_coverage'])
    def test_graph_bypassed_callbacks_are_unattributed(self):
        t,d,_=self.fixture();d['events']=[];r=associate(t,d,[],'producer','request')
        self.assertFalse(r['semantic_launch_coverage_present']);self.assertFalse(r['complete_semantic_launch_coverage']);self.assertEqual(len(r['unobserved_module_paths']),384)
    def test_partial_module_inventory_cannot_establish_complete_coverage(self):
        t,d,r=self.fixture();t['selected_kernels']=t['selected_kernels'][:2]
        result=associate(t,d,r,'producer','request')
        self.assertTrue(result['all_selected_launches_scope_classified'])
        self.assertFalse(result['complete_semantic_launch_coverage'])
    def test_unmatched_sidecar_or_wrong_request_is_rejected(self):
        t,d,r=self.fixture()
        with self.assertRaisesRegex(AssertionError,'sidecar mismatch'):associate(t,d,r[:1],'producer','request')
        with self.assertRaises(AssertionError):associate(t,d,r,'producer','different-request')


if __name__=='__main__':unittest.main()
