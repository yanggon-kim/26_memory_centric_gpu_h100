"""Selected-request module NVTX scopes; no tensor copies, events or synchronization.

Hooks can change compilation behavior and graph replay can bypass them. Only
actual launch-correlated ranges support instrumented module attribution.
"""
import hashlib
import inspect
from pathlib import Path
import re
import threading
import time

PROTOCOL = 'native_module_forward_NVTX_v1'
SOURCE_AT_IMPORT = Path(__file__).read_bytes()
CATEGORIES = {
    None: 'layer_other',
    'self_attn.qkv_proj': 'qkv_linear',
    'self_attn.o_proj': 'attention_output_linear',
    'self_attn.attn': 'attention_backend_including_KV',
    'mlp.gate_up_proj': 'mlp_input_linear',
    'mlp.down_proj': 'mlp_output_linear',
}
PATTERN = re.compile(r'model\.layers\.(\d+)(?:\.(self_attn\.(?:qkv_proj|o_proj|attn)|mlp\.(?:gate_up_proj|down_proj)))?')
EXTRA_MODULES={'model':'model_outer','model.embed_tokens':'token_embedding','logits_processor':'logits_processor'}


class ModuleRanges:
    def __init__(self, model, push, pop, layers=64):
        selected = []
        for name, module in model.named_modules():
            match = PATTERN.fullmatch(name)
            if match:
                selected.append((name, module, int(match[1]), CATEGORIES[match[2]]))
            elif name in EXTRA_MODULES:
                selected.append((name,module,None,EXTRA_MODULES[name]))
        expected = {(layer, category) for layer in range(layers) for category in CATEGORIES.values()}
        core=[(l,c) for _,_,l,c in selected if l is not None]
        assert len(core) == len(expected) and set(core) == expected, 'complete exact module map required'
        self.push, self.pop = push, pop
        self.events, self.bindings, self.handles = [], [], []
        self.active = None
        self.lock = threading.RLock()
        self.stacks = {}
        sources = {}
        try:
            for name, module, layer, category in selected:
                cls = type(module)
                source = inspect.getsourcefile(cls)
                if source and source not in sources:
                    sources[source] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
                binding = {'module':name,'layer':layer,'category':category,
                    'class':cls.__module__+'.'+cls.__qualname__,
                    'class_source':source,'class_source_sha256':sources.get(source)}
                self.bindings.append(binding)
                def before(mod, args, binding=binding):
                    with self.lock:
                        if self.active is None:return
                        tid = threading.get_ident()
                        stack = self.stacks.setdefault(tid, [])
                        index = len(self.events)
                        event = {**binding, **self.active, 'index':index,'thread_id':tid,
                            'parent':stack[-1]['index'] if stack else None,
                            'host_start_unix_ns':time.time_ns(),'host_end_unix_ns':None,
                            'status':'opening','pushed':False}
                        event['label'] = f'h200_model/{index}/{binding["category"]}/{binding["module"]}'
                        self.events.append(event);stack.append(event)
                        try:self.push(event['label'])
                        except BaseException:
                            event.update(status='push_failed',host_end_unix_ns=time.time_ns())
                            raise
                        event.update(status='open',pushed=True)
                def after(mod, args, output, binding=binding):
                    with self.lock:
                        stack = self.stacks.get(threading.get_ident(), [])
                        if not stack:return
                        assert stack[-1]['module'] == binding['module'], 'module/NVTX nesting mismatch'
                        event = stack.pop()
                        if not event['pushed']:return
                        try:self.pop()
                        except BaseException:
                            event.update(status='pop_failed',host_end_unix_ns=time.time_ns())
                            raise
                        event.update(status='closed',host_end_unix_ns=time.time_ns())
                self.handles.append(module.register_forward_pre_hook(before))
                self.handles.append(module.register_forward_hook(after,always_call=True))
        except BaseException:
            for handle in reversed(self.handles):handle.remove()
            raise

    def activate(self, request):
        with self.lock:
            assert not any(self.stacks.values()), 'cannot change request during an open module range'
            if request is not None:
                assert set(request) == {'request_id','role','mode','trial'}
                assert request['role'] in ('producer','consumer')
                assert request['mode'] == 'metadata_control' and request['trial'] == 3
            self.active = dict(request) if request is not None else None

    def finish(self):
        with self.lock:
            document = {'protocol':PROTOCOL,'bindings':self.bindings,'events':self.events,
                'actual_loaded_collector_sha256':hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
                'open_range_count':sum(map(len,self.stacks.values())),
                'active_request':self.active,'clean_timing_qualified':False,
                'scope':'Actual selected-request module callbacks only. Class/source bindings are explicit; attention backend may include fused KV work. Callbacks may change compilation and graph replay may bypass them. Host spans are not GPU durations. CUDA launch correlation and functional/source/isolation gates are mandatory; unmatched activity remains unattributed.'}
            if not document['open_range_count']:
                for handle in reversed(self.handles):handle.remove()
                self.handles.clear()
                document['hooks_removed'] = True
            else:document['hooks_removed'] = False
            return document


def install(worker):
    import torch
    assert not hasattr(worker,'_h200_native_semantic_ranges'), 'semantic hooks already installed'
    ranges = ModuleRanges(worker.model_runner.model,torch.cuda.nvtx.range_push,torch.cuda.nvtx.range_pop)
    worker._h200_native_semantic_ranges = ranges
    return {'protocol':PROTOCOL,'bindings':ranges.bindings,'expected_layers':64,
        'instrumented_only':True,'actual_forward_coverage':'pending selected request'}


def preserve_class_sources(installation, output):
    """Preserve the exact inspected installed class files before capture."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    copied={}
    for binding in installation['bindings']:
        path=binding['class_source'];digest=binding['class_source_sha256']
        assert path and digest, 'module class source unavailable'
        if digest in copied:continue
        content=Path(path).read_bytes()
        assert hashlib.sha256(content).hexdigest()==digest, 'module class source changed before capture'
        target=output/(digest+'.py')
        if target.exists():assert target.read_bytes()==content
        else:target.write_bytes(content)
        copied[digest]=str(target)
    return copied


def activate(worker, request):
    worker._h200_native_semantic_ranges.activate(request)


def finish(worker):
    return worker._h200_native_semantic_ranges.finish()
