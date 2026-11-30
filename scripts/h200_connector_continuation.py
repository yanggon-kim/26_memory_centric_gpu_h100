"""Separate post-diagnostic serving cohort and reviewed same-job task queue.

Original functional and capture roots are closed before this controller starts.
The serving coordinator runs in its own process to isolate h200_session globals.
"""
import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import traceback

from h200_priority_campaign import PACKAGE,load,write,publish,limitation,continue_allocation,config
from h200_native_functional_campaign import copy_role,role_environment
from h200_native_transport_pair import stop_owned_role


def prepare(core, root):
    assert not root.exists(), 'continuation roots are never reused'
    sessions=[load(core/f'gpu{i}/session.json') for i in range(2)]
    job=os.environ['SLURM_JOB_ID']
    assert all(s['slurm_job_id']==job for s in sessions)
    assert len({s['gpu_uuid'] for s in sessions})==2
    assert len({s['frozen_source_identity'] for s in sessions})==1
    for folder in ('environment','results','logs','analysis','control'):
        (root/folder).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Post-diagnostic continuation\n\n'
        'New evidence cohort on the same allocated UUIDs and immutable source. '
        'Original functional/capture archive inputs are not modified. GPU0 runs '
        'a bounded full-device finite serving development pilot, including its '
        'own three-policy gate and strict full-output HF reference. GPU1 is '
        'available for reviewed single-device tasks. No clean serving or energy '
        'qualification is inferred from coordinator exit status.\n')
    for i in range(2):
        copy_role(core/f'gpu{i}',root/f'gpu{i}')
        for folder in ('configs','profiles'):(root/f'gpu{i}'/folder).mkdir(exist_ok=True)
        (root/f'gpu{i}/analysis/report.md').write_text('# Independent continuation worker\n\nNo new measurements yet.\n')
    write(root/'environment/admission.json',{'source_core':str(core),'job_id':job,
        'gpu_uuids':[s['gpu_uuid'] for s in sessions],
        'scope':'Actual allocation, idle UUID and producer lock are reverified by every task; no prior timing or reference qualification transfers.'})
    # This is a fresh event-control pilot, not another acquisition of the
    # clock-rejected physical-counter cohort. Its oracle is checked separately.
    cfg=config(root/'gpu1','graph',4096,3,1)
    output=root/'gpu1/runs/P2a_ordinary_window_pilot'
    write(root/'control/01_ordinary_window.task.json',dict(id='P2a_ordinary_window_pilot',gpu=1,
        script='shoreline_decode.py',timeout_s=600,arguments=['--config',str(cfg),'--output',str(output),
        '--ordinary-control','--generated-tokens','64']))
    write(root/'control/02_ordinary_window_hf.task.json',dict(id='P2a_ordinary_window_pilot_hf',gpu=1,
        script='hf_full_reference.py',timeout_s=240,arguments=['--source-run',str(output/'run.json'),
        '--output',str(root/'gpu1/results/P2a_ordinary_window_pilot_hf.json')]))
    limitation(root,'ordinary_window_pilot_scope','New event-window pilot repairs a prior early return, but selected-window clock endpoints and intrusion calibration remain unresolved; no clean matched bandwidth or latency claim.',
        'control/01_ordinary_window.task.json; control/02_ordinary_window_hf.task.json',
        'Versioned guard repair; three3tick event windows with own full64outputs and strict HF task; all prior rejected cohorts retained',
        'Verify actual event-window records, source/output/clock evidence and matched scope before quantitative counter/clean joins')
    return sessions


def serving_worker(root):
    from h200_priority_campaign import Worker
    from h200_spare_serving_followup import capture
    worker=Worker(root,root/'session.json')
    cutoff=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']
    try:
        result=capture(worker,cutoff)
        write(root/'results/worker_outcome.json',result)
        if result['status']=='functional_captured_pending_CPU_review':
            from h200_review_serving_pilot import review
            review(root)
    except Exception as error:
        write(root/'results/worker_outcome.json',{'status':'failed','error':str(error),'traceback':traceback.format_exc()})
        limitation(root,'post_diagnostic_serving',str(error),'results/worker_outcome.json',
            'Independent coordinator with allocation/idle/lock gates and conservative complete-case admission',
            'Inspect preserved first failure before a bounded repair; no timing or goodput claim')
        raise
    finally:
        publish(root,'H200 post-diagnostic serving: preserve actual pilot disposition')


def serving_controller_command(session, frozen_scripts, root):
    """Use repository paths for orchestration; numerical children stay frozen."""
    names = ('h200_connector_continuation.py', 'h200_priority_campaign.py',
             'h200_spare_serving_followup.py', 'h200_session.py')
    checked = {}
    import hashlib
    for name in names:
        source = PACKAGE/'scripts'/name
        frozen = frozen_scripts/name
        assert source.read_bytes() == frozen.read_bytes(), 'controller differs from frozen source: '+name
        checked[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    write(root/'environment/serving_controller_path_admission.json', {
        'live_paths_equal_frozen': checked,
        'source_identity': session['frozen_source_identity'],
        'scope': 'Repository orchestration paths only; Worker numerical producer/reference commands remain immutable frozen entrypoints.'})
    return [session['python'], PACKAGE/'scripts/h200_connector_continuation.py',
            '--serving-worker', root/'gpu0']


def continue_after(core):
    root=core.with_name(core.name+'_continuation')
    sessions=prepare(core,root)
    session,scripts,env=role_environment(root/'gpu0')
    # Independent import-time session identity; numerical source remains frozen.
    command=serving_controller_command(session,scripts,root)
    process=None
    with (root/'logs/serving_coordinator.log').open('x') as log:
        try:
            process=subprocess.Popen(list(map(str,command)),cwd=PACKAGE,env=env,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            end=min(dt.datetime.fromisoformat(s['allocation_end']) for s in sessions)
            continue_allocation(root,end,900,
                unavailable_gpus=lambda:{0} if process.poll() is None else set())
        finally:
            if process is not None:
                stop_owned_role(process,root/'gpu0')
                write(root/'results/serving_coordinator.json',{'exit_code':process.returncode,
                    'scientific_gate':'Separate worker evidence; never inferred from coordinator exit0'})
            publish(root,'H200 post-diagnostic continuation: checkpoint completed and unresolved tasks')
            subprocess.run([sys.executable,PACKAGE/'scripts/archive_h200_priority.py','--root',root,
                '--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives'],check=True,timeout=180)
            publish(root,'H200 post-diagnostic continuation: publish verified archive receipt')
    return root


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serving-worker',type=Path,required=True)
    serving_worker(p.parse_args().serving_worker)
