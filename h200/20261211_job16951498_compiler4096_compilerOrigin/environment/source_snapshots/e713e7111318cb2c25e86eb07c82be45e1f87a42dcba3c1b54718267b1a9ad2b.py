"""One bounded optimized B1/C1024 full64 compiler-origin diagnostic."""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import traceback

from h200_compiler_artifacts import PROTOCOL, compilation_settings, actual_settings, observed_compilation_settings, export_artifacts


def main(args):
    assert os.environ.get('H200_SESSION_CONFIG') and os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu_uuid
    import h200_session as hs
    proof = hs.verify_allocation()
    assert proof and proof['state'] == 'RUNNING'
    session = hs.SESSION
    assert Path(__file__).resolve() == Path(session['frozen_source_root'])/'scripts'/Path(__file__).name
    assert args.mode == 'timing' and args.generated_tokens == 64 and not args.collect_worker_metadata
    cfg = json.loads(Path(args.config).read_text())
    assert cfg['batch_sizes'] == [1] and cfg['context_lengths'] == [1024]
    assert cfg['warmup_trials'] == cfg['trials'] == 3 and cfg['seed'] == 20261013
    assert not cfg.get('decode_conditioning') and not cfg['engine']['enforce_eager']
    assert 'compilation_config' not in cfg['engine'], 'one declared compiler override only'
    assert proof['effective_launch_cutoff_unix_s'] - time.time() > 1800
    args.output.mkdir(parents=True, exist_ok=False)
    work = Path(session['workspace'])/('compiler_origin_'+args.output.name)
    work.mkdir(exist_ok=False)
    sources = {k:work/k for k in ('debug', 'vllm_cache', 'inductor_cache', 'triton_cache')}
    for directory in sources.values():
        directory.mkdir(exist_ok=False)
    requested = compilation_settings(sources['debug'], sources['vllm_cache'])
    cfg['engine']['compilation_config'] = requested
    config_path = args.output/'compiler_config.json'
    config_path.write_text(json.dumps(cfg, indent=2)+'\n')
    args.config = str(config_path)
    os.environ.update(VLLM_DISABLE_COMPILE_CACHE='1', VLLM_USE_AOT_COMPILE='1',
        TORCH_COMPILE_DEBUG='1', INDUCTOR_PROVENANCE='1',
        TORCH_COMPILE_DEBUG_DIR=str(sources['debug']), TORCHINDUCTOR_CACHE_DIR=str(sources['inductor_cache']),
        TRITON_CACHE_DIR=str(sources['triton_cache']))
    ledger = dict(status='starting', protocol=PROTOCOL, GPU_execution=True,
        actor_pid=os.getpid(),
        compile_cache_policy=dict(VLLM_DISABLE_COMPILE_CACHE=os.environ['VLLM_DISABLE_COMPILE_CACHE'],
            VLLM_USE_AOT_COMPILE=os.environ['VLLM_USE_AOT_COMPILE'],
            scope='Distinct compiler-origin diagnostic: retain AOT execution and skip serialization cache'),
        requested_compilation=requested, source_identity=session['frozen_source_identity'],
        gpu_uuid=args.gpu_uuid, allocation=proof, ticks=[], actual_compilation=None,
        clean_timing_qualified=False, semantic_associations_verified=False, producer_penalty_qualified=False,
        serving_qualified=False, primary_J_per_token=None,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Instrumented cold-compiler origin and synchronized request/tick diagnostic. No clean timing, calibrated intrusion, semantic attribution or producer/serving claim.')
    def save():
        (args.output/'compiler_origin.json').write_text(json.dumps(ledger,indent=2)+'\n')
    save()
    # Bound runtime and local compiler artifacts independently of shared-storage exports.
    stop = threading.Event()
    budget_error = []
    def budget_guard():
        deadline = min(time.time()+1800, proof['effective_launch_cutoff_unix_s']-30)
        while not stop.wait(2):
            count = size = 0
            for path in work.rglob('*'):
                try:
                    if path.is_file():
                        count += 1
                        size += path.stat().st_size
                except FileNotFoundError:
                    pass
                if count > 10000 or size > 1024**3:
                    break
            if count > 10000 or size > 1024**3 or time.time() >= deadline:
                budget_error.append(dict(files=count, bytes=size, deadline=deadline))
                os.kill(os.getpid(), signal.SIGUSR1)
                return
    def exceeded(number, frame):
        raise RuntimeError('compiler pilot runtime/storage bound exceeded: '+repr(budget_error))
    previous_signal = signal.signal(signal.SIGUSR1, exceeded)
    guard = threading.Thread(target=budget_guard, daemon=True)
    guard.start()
    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    baseline = cls = original_init = original_trial = None
    try:
        import torch
        import vllm
        from vllm import envs as vllm_envs
        assert vllm_envs.VLLM_DISABLE_COMPILE_CACHE is True
        assert vllm_envs.VLLM_USE_AOT_COMPILE is True
        import controlled_vllm_experiments as baseline
        cls = vllm.LLM
        original_init = cls.__init__
        def initialize(self, *pos, **kw):
            result = original_init(self, *pos, **kw)
            actual = self.llm_engine.vllm_config.compilation_config
            observed = observed_compilation_settings(actual)
            ledger['actual_compilation'] = observed
            save()
            assert actual_settings(observed, requested)
            assert observed['mode']==3, 'optimized VLLM_COMPILE mode required'
            return result
        cls.__init__ = initialize
        original_trial = baseline.run_trial
        def trial(engine, prompts, sampling, prefix, torch, output, *pos, **kw):
            selected = args.external_profiler and prefix.endswith('_measured0')
            original_step = engine.step
            ticks = []
            def step():
                index = len(ticks)
                label = f'compiler_origin:{prefix}:tick{index}'
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(label)
                row = dict(prefix=prefix, tick=index, phase='prefill' if index==0 else 'decode',
                    range=label, started_unix_ns=time.time_ns())
                ticks.append(row)
                try:
                    outputs = original_step()
                    torch.cuda.synchronize()
                    row.update(finished_unix_ns=time.time_ns(),
                        request_ids=[r.request_id for r in outputs],
                        output_ids=[list(r.outputs[0].token_ids) for r in outputs])
                    assert len(outputs)==1 and len(row['output_ids'][0])==index+1
                    return outputs
                finally:
                    torch.cuda.nvtx.range_pop()
            engine.step = step
            if selected:
                torch.cuda.profiler.start()
                torch.cuda.nvtx.range_push('compiler_origin_request/'+prefix)
            try:
                kw['profile_capture'] = False
                result = original_trial(engine,prompts,sampling,prefix,torch,output,*pos,**kw)
                assert len(ticks)==64 and result['decode_iterations']==63
                ledger['ticks'].extend(ticks)
                save()
                if selected:
                    (args.output/'selected_full64.json').write_text(json.dumps(dict(prefix=prefix,
                        actor_pid=os.getpid(),
        compile_cache_policy=dict(VLLM_DISABLE_COMPILE_CACHE=os.environ['VLLM_DISABLE_COMPILE_CACHE'],
            VLLM_USE_AOT_COMPILE=os.environ['VLLM_USE_AOT_COMPILE'],
            scope='Distinct compiler-origin diagnostic: retain AOT execution and skip serialization cache'), request_range='compiler_origin_request/'+prefix,
                        output_ids=result['output_ids'], ticks=ticks, synchronized_after_every_tick=True),indent=2)+'\n')
                return result
            finally:
                engine.step = original_step
                if selected:
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.profiler.stop()
        baseline.run_trial = trial
        baseline.main(args)
        assert len(ledger['ticks'])==6*64 and ledger['actual_compilation']
        native_path = args.output/'run.json'
        native = json.loads(native_path.read_text())
        native.update(classification='measured-real-GPU-instrumented', baseline_comparison_eligible=False,
            compiler_origin_protocol=PROTOCOL, clean_timing_qualified=False,
            semantic_associations_verified=False, producer_penalty_qualified=False, serving_qualified=False)
        native_path.write_text(json.dumps(native,indent=2)+'\n')
        ledger['status'] = 'execution_complete_pending_artifact_export'
    except BaseException as error:
        ledger.update(status='failed_or_partial',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        if baseline is not None and original_trial is not None:
            baseline.run_trial = original_trial
        if cls is not None and original_init is not None:
            cls.__init__ = original_init
        faulthandler.cancel_dump_traceback_later()
        stop.set()
        guard.join(timeout=10)
        signal.signal(signal.SIGUSR1, previous_signal)
        ledger['budget_guard_stopped'] = not guard.is_alive()
        ledger['budget_errors'] = budget_error
        try:
            ledger['artifacts'] = export_artifacts(sources, args.output/'compiler_artifacts')
            if ledger['status']=='execution_complete_pending_artifact_export':
                ledger['status'] = ('compiler_artifacts_captured_pending_origin_and_launch_review'
                    if ledger['artifacts']['complete_export'] and ledger['artifacts']['nonempty_mapping_exported']
                    else 'execution_complete_origin_export_incomplete_or_empty')
        except BaseException as error:
            ledger['artifact_export_error'] = repr(error)
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'gpu-uuid'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=('timing',),default='timing')
    parser.add_argument('--generated-tokens',type=int,default=64)
    parser.add_argument('--batch',type=int)
    parser.add_argument('--context',type=int)
    parser.add_argument('--external-profiler',action='store_true')
    parser.add_argument('--collect-worker-metadata',action='store_true')
    main(parser.parse_args())
