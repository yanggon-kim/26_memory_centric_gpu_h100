"""Instrumented finite eager module callbacks; CPU/trace admission stays external."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from h200_native_semantic_ranges import ModuleRanges, preserve_class_sources

PROTOCOL = 'native_finite_eager_module_NVTX_v2_outer_forward'
SOURCE_AT_IMPORT = Path(__file__).read_bytes()


def descriptor(role, requests):
    assert role in ('producer', 'consumer') and len(requests) == 2
    assert all(len(r['prompt_token_ids']) == 4096 and len(r['expected_output_ids']) == 64 for r in requests)
    assert len({tuple(r['prompt_token_ids']) for r in requests}) == 2
    ids = [r['id'] for r in requests]
    assert all(isinstance(rid, str) and rid for rid in ids) and len(set(ids)) == 2
    return dict(role=role, request_ids=ids, prompt_tokens=4096, generated_tokens=64,
                mode='finite_eager_payload_proof', protocol=PROTOCOL)


class FiniteRanges(ModuleRanges):
    """Reuse unchanged hook implementation under an explicit finite protocol."""
    def __init__(self, model, push, pop, layers=64):
        super().__init__(model, push, pop, layers=layers)
        self.outer_forward_state = None
        try:
            positions = [i for i, row in enumerate(self.bindings) if row['category'] == 'model_outer']
            assert len(positions) == 1, 'exactly one outer model required'
            index = positions[0]
            module = dict(model.named_modules())[self.bindings[index]['module']]
            assert getattr(module, 'do_not_compile', None) is True, 'eager direct-forward branch required'
            pre_handle, post_handle = self.handles[2*index:2*index+2]
            before = module._forward_pre_hooks[pre_handle.id]
            after = module._forward_hooks[post_handle.id]
            original = module.forward
            state = dict(module=module, original=original,
                         had_instance_forward='forward' in module.__dict__,
                         instance_forward=module.__dict__.get('forward'))
            def forward(*args, **kwargs):
                before(module, args)
                result = None
                try:
                    result = original(*args, **kwargs)
                    return result
                finally:
                    after(module, args, result)
            state['wrapper'] = forward
            # Remove only this collector's two outer hooks. Other hooks remain.
            pre_handle.remove()
            post_handle.remove()
            del self.handles[2*index:2*index+2]
            module.forward = forward
            self.outer_forward_state = state
            self.outer_dispatch = dict(mode='instance_forward_wrapper',
                do_not_compile=module.do_not_compile,
                class_call=type(module).__call__.__qualname__,
                original_had_instance_forward=state['had_instance_forward'])
        except BaseException:
            for handle in reversed(self.handles):
                handle.remove()
            self.handles.clear()
            raise

    def restore_outer_forward(self):
        state = self.outer_forward_state
        if state is None:
            return
        module = state['module']
        assert module.__dict__.get('forward') is state['wrapper'], 'outer wrapper replaced during capture'
        if state['had_instance_forward']:
            module.forward = state['instance_forward']
        else:
            delattr(module, 'forward')
        self.outer_forward_state = None

    def activate_capture(self, value):
        assert set(value) == {'role', 'request_ids', 'prompt_tokens', 'generated_tokens', 'mode', 'protocol'}
        assert value['protocol'] == PROTOCOL and value['mode'] == 'finite_eager_payload_proof'
        assert value['role'] in ('producer', 'consumer')
        assert value['prompt_tokens'] == 4096 and value['generated_tokens'] == 64
        ids = value['request_ids']
        assert len(ids) == len(set(ids)) == 2 and all(isinstance(rid, str) and rid for rid in ids)
        with self.lock:
            assert self.active is None and not self.events and not any(self.stacks.values())
            self.capture_descriptor = dict(value)
            # A capture-wide identity, explicitly not a per-request attribution.
            self.active = dict(request_id='capture_' + hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                               role=value['role'], mode=value['mode'], trial=0)

    def finish_capture(self):
        with self.lock:
            if not any(self.stacks.values()):
                self.active = None
            result = super().finish()
            if result['hooks_removed']:
                self.restore_outer_forward()
            result.update(outer_dispatch=self.outer_dispatch, outer_forward_restored=self.outer_forward_state is None)
            result.update(finite_protocol=PROTOCOL,
                finite_adaptor_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
                capture_descriptor=getattr(self, 'capture_descriptor', None))
            return result


def install(worker):
    import torch
    config = worker.vllm_config
    assert config.model_config.enforce_eager is True
    assert str(config.model_config.dtype) in ('torch.bfloat16', 'bfloat16')
    assert config.model_config.quantization is None and config.scheduler_config.max_num_seqs == 1
    assert not hasattr(worker, '_h200_finite_eager_semantics')
    ranges = FiniteRanges(worker.model_runner.model, torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop)
    worker._h200_finite_eager_semantics = ranges
    return dict(protocol=PROTOCOL, actor_pid=os.getpid(), bindings=ranges.bindings,
                expected_layers=64, actual_forward_coverage='pending_capture')


def begin(worker, value):
    worker._h200_finite_eager_semantics.activate_capture(value)
    return dict(protocol=PROTOCOL, actor_pid=os.getpid(), active=True)


def finish(worker):
    ranges = worker._h200_finite_eager_semantics
    result = ranges.finish_capture()
    if result['hooks_removed']:
        del worker._h200_finite_eager_semantics
    return result


def coverage(collector, role):
    expected_calls = 2 if role == 'producer' else 126
    counts = Counter(event['module'] for event in collector['events'] if event['status'] == 'closed')
    core = [row for row in collector['bindings'] if row['layer'] is not None or row['category'] == 'model_outer']
    missing = [{'module':row['module'], 'observed':counts[row['module']], 'expected':expected_calls}
               for row in core if counts[row['module']] != expected_calls]
    failures = [event['index'] for event in collector['events'] if event['status'] != 'closed']
    return dict(expected_forward_calls=expected_calls, observed_module_calls=dict(counts),
                count_mismatches=missing, failed_event_indices=failures,
                all_expected_callbacks_observed=not missing and not failures,
                scope='Callback-count observation only. Actual CUDA launch correlation and trace completeness remain mandatory.')


class CaptureModules:
    def __init__(self, engine, output, role, requests):
        self.engine, self.output = engine, Path(output)
        self.value = descriptor(role, requests)
        self.finished = False
        self.installed = False
        self.data = dict(protocol=PROTOCOL, role=role, status='preparing', actor_pid=os.getpid(),
                         capture_descriptor=self.value, clean_timing_qualified=False,
                         serving_qualified=False, actual_decoder_kernel_restriction_qualified=False,
                         primary_J_per_token=None)
        try:
            self.data['installation'] = self.rpc(install)
            self.installed = True
            assert self.data['installation']['actor_pid'] == os.getpid()
            self.data['class_source_snapshots'] = preserve_class_sources(
                self.data['installation'], self.output / 'finite_semantic_class_sources')
            self.data['status'] = 'installed_not_active'
        except BaseException as error:
            self.data.update(status='preparation_failed', error=repr(error))
            if self.installed:
                try:
                    self.data['collector'] = self.rpc(finish)
                except BaseException as cleanup_error:
                    self.data['cleanup_error'] = repr(cleanup_error)
            self.persist()
            raise

    def rpc(self, method, args=()):
        values = self.engine.collective_rpc(method, timeout=30, args=args)
        assert len(values) == 1, 'one in-process worker required'
        return values[0]

    def persist(self):
        path = self.output / 'finite_semantic_modules.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.data, indent=2) + '\n')
        temporary.replace(path)

    def start(self):
        assert self.installed and not self.finished
        self.data['activation'] = self.rpc(begin, (self.value,))
        assert self.data['activation']['actor_pid'] == os.getpid()
        self.data['status'] = 'active'

    def close(self):
        if self.finished:
            return
        try:
            collector = self.rpc(finish)
            self.data['collector'] = collector
            self.data['coverage'] = coverage(collector, self.value['role'])
            self.data['status'] = 'closed_callbacks_external_trace_review_pending'
            assert collector['hooks_removed'] is True and collector['open_range_count'] == 0
            self.finished = True
        except BaseException as error:
            self.data.update(status='partial_or_failed', error=repr(error))
            raise
        finally:
            self.persist()


def profile_diagnostics(database, actor_pid):
    """Attribute every exported diagnostic; no absence-based completeness claim."""
    import sqlite3
    assert type(actor_pid) is int and actor_pid > 1
    database = Path(database).resolve()
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute('PRAGMA query_only=ON')
        processes = [dict(row) for row in connection.execute('SELECT globalPid,pid FROM PROCESSES')]
        assert len({row['globalPid'] for row in processes}) == len(processes)
        actors = [row['globalPid'] for row in processes if row['pid'] == actor_pid]
        assert len(actors) == 1, 'missing/ambiguous profiler actor PID'
        actor = actors[0]
        kernel_owners = {row[0] for row in connection.execute('SELECT DISTINCT globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL')}
        assert actor in kernel_owners, 'actor has no captured kernels'
        levels = {row['id']:row['label'] for row in connection.execute('SELECT id,label FROM ENUM_DIAGNOSTIC_SEVERITY_LEVEL')}
        diagnostics, blocking = [], []
        for raw in connection.execute('SELECT * FROM DIAGNOSTIC_EVENT'):
            row = dict(raw)
            row['level_label'] = levels.get(row['severity'], 'Unmapped')
            row['owner_scope'] = 'actor' if row['globalPid'] == actor else (
                'global_or_unattributed' if row['globalPid'] in (None, 0) else 'other_process')
            noninformational = row['level_label'] not in ('Info', 'Verbose')
            row['blocks_completeness_admission'] = noninformational and (
                row['owner_scope'] != 'other_process' or row['level_label'] == 'Error')
            diagnostics.append(row)
            if row['blocks_completeness_admission']:
                blocking.append(row)
    finally:
        connection.close()
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    return dict(status='actor_diagnostics_block_trace_completeness' if blocking else 'no_blocking_exported_diagnostics_observed',
        database=str(database), database_sha256=before, actor_pid=actor_pid,
        exported_actor_globalPid=actor, diagnostics=diagnostics, blocking_diagnostics=blocking,
        trace_completeness_qualified=False, actual_decoder_kernel_restriction_qualified=False,
        clean_timing_qualified=False, serving_qualified=False,
        scope='Exported diagnostics with explicit process attribution. No blocking warning is not proof of trace completeness. Other-process warnings remain recorded; errors in any process block admission.')
