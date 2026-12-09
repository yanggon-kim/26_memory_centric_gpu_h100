"""Owned bounded compiler-origin prerequisite; no quantitative timing claim."""
from pathlib import Path
import time
from h200_priority_campaign import config, load, write, sha, valid_tokens, strict_reference_record, limitation


def capture(worker):
    root=worker.root
    available=lambda:worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
    assert available()>=4500, 'complete CPU/native/reference/profile bounds do not fit'
    api=root/'results/compiler_config_api.json'
    env=worker.hs.environment();env['CUDA_VISIBLE_DEVICES']=''
    proc=worker.hs.run(root,'compiler_config_api',[worker.py,worker.script/'h200_compiler_config_probe.py',
        '--output',api],90,gpu=False,env=env)
    assert proc['status']=='complete' and api.exists(), 'bounded node-local CPU configuration preflight failed'
    preflight=load(api)
    assert preflight['status']=='CPU_inductor_config_accepted_no_compilation_or_GPU'
    assert preflight['settings_restored'] and preflight['CUDA_initialized_before_or_after'] is False
    cfg=config(root,'graph',1024,3,1)
    def command(output):
        return [worker.py,worker.script/'h200_compiler_provenance_pilot.py','--config',cfg,
            '--gpu-uuid',worker.uuid,'--output',output]
    native=root/'runs/compiler_origin_native'
    produced=worker.execute('compiler_origin_native',command(native),timeout=1800)
    assert produced['status']=='complete' and valid_tokens(load(native/'run.json'))
    hf=root/'results/compiler_origin_native_hf.json'
    oracle=worker.execute('compiler_origin_native_hf',[worker.py,worker.script/'hf_full_reference.py',
        '--source-run',native/'run.json','--gpu-uuid',worker.uuid,'--output',hf],timeout=660)
    assert oracle['status']=='complete' and strict_reference_record(load(hf),sha(native/'run.json'))
    meta=load(native/'compiler_origin.json')
    assert meta['budget_guard_stopped'] and not meta['budget_errors']
    if meta['status']!='compiler_artifacts_captured_pending_origin_and_launch_review':
        limitation(root,'compiler_origin_export','Fresh exact-output compiler origin export incomplete/empty',
            'runs/compiler_origin_native/compiler_origin.json',
            'Actual compiler settings, unique caches, bounded artifact export and unchanged full64dualHF retained',
            'Inspect raw export/config failure before a distinct repair; do not retry unchanged or claim semantic timing')
        return dict(status='compiler_origin_export_blocked_after_strict_reference',performance_qualified=False,serving_qualified=False)
    assert available()>=2100, 'complete bounded Nsight capture and export do not fit'
    output=root/'runs/compiler_origin_nsys';report=root/'profiles/compiler_origin_nsys'
    profile_command=[worker.cuda/'bin/nsys','profile','--sample=none','--cpuctxsw=none',
        '--trace=cuda,nvtx','--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
        '--capture-range-end=stop','--output='+str(report)]+command(output)+['--external-profiler']
    profile=worker.execute('compiler_origin_nsys',profile_command,timeout=1800)
    assert profile['status']=='complete' and valid_tokens(load(output/'run.json'),load(native/'run.json')['cases'][0]['trials'][0]['output_ids'])
    metadata=load(output/'compiler_origin.json')
    assert metadata['status']=='compiler_artifacts_captured_pending_origin_and_launch_review'
    assert metadata['budget_guard_stopped'] and not metadata['budget_errors']
    assert (output/'selected_full64.json').exists() and report.with_suffix('.nsys-rep').is_file()
    database=report.with_suffix('.sqlite')
    exported=worker.execute('compiler_origin_nsys_export',[worker.cuda/'bin/nsys','export','--type=sqlite',
        '--output='+str(database),report.with_suffix('.nsys-rep')],gpu=False,timeout=180)
    assert exported['status']=='complete' and database.stat().st_size>0
    result=dict(status='compiler_origin_pilot_captured_pending_independent_review',
        numerical_identity=worker.settings['frozen_source_identity'],gpu_uuid=worker.uuid,
        native=str(native),profiled=str(output),database=str(database),database_sha256=sha(database),
        report_sha256=sha(report.with_suffix('.nsys-rep')),full64_dynamic_StaticCache_verified=True,
        semantic_associations_verified=False,clean_timing_qualified=False,
        performance_qualified=False,serving_qualified=False,primary_J_per_token=None,
        scope='One instrumented compiler-origin acquisition with3warmups/3trials per execution. Fresh cache directories, synchronized request/tick records and raw Nsight graph metadata retained. Origin-to-launch/category associations and intrusion calibration remain independent gates.')
    write(root/'results/compiler_origin_pilot.json',result)
    with (root/'analysis/report.md').open('a') as stream:
        stream.write('\nCompiler-origin metadata and full64 references captured. No clean latency, producer penalty, semantic-category coverage or serving qualification. See results/compiler_origin_pilot.json and raw artifacts.\n')
    return result
