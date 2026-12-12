"""Explicit synchronized measurement completion, before process teardown.

No missing-PID exemption: the actor stays alive while the supervisor takes its
last strict sample. Legacy supervision is unchanged unless explicitly enabled.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import time

PROTOCOL='synchronized_actor_completion_v1'
VARIABLE='H200_ACTOR_COMPLETION_SPEC'
FILES=('run.json','profiler_capture_gate.json','connector_host_spans.json','cleanup.json')


def completion_files(spec):
    kind=spec.get('kind','connector')
    assert kind in ('connector','known_data_transport','native_eager_finite_v1'), 'unknown completion kind'
    if kind=='native_eager_finite_v1':return ('run.json','eager_worker_capture_gate.json','cleanup.json')
    return ('run.json',) if kind=='known_data_transport' else FILES


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())


def checked_path(path):
    path=Path(path)
    assert path.is_absolute() and path.parent.resolve()==path.parent
    assert not path.parent.is_symlink() and not path.is_symlink(), 'completion path is symlinked'
    return path


def live_identity(pid):
    fields=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
    assert fields[0] not in ('Z','X'), 'completion actor is no longer live'
    status=Path('/proc/'+str(pid)+'/status').read_text().splitlines()
    uid=int(next(s.split()[1] for s in status if s.startswith('Uid:')))
    assert uid==os.getuid(), 'completion actor owner differs'
    return {'start_ticks':int(fields[19]),'uid':uid}


def atomic_new(path,data):
    path=Path(path)
    assert not path.exists() and not path.is_symlink(), 'completion artifact already exists'
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('x') as stream:json.dump(data,stream,sort_keys=True)
    try:
        os.link(temporary,path)
    finally:temporary.unlink()


def create(root,label,session,output,deadline,kind='connector'):
    assert re.fullmatch(r'[A-Za-z0-9_]+',label)
    root=Path(root).resolve();output=Path(output).resolve()
    assert (root/'results').resolve()==root/'results' and not (root/'results').is_symlink()
    assert output.is_relative_to(root/'runs') and not output.exists()
    folder=root/'results'/('actor_completion_'+label)
    assert not folder.exists() and not folder.is_symlink()
    folder.mkdir()
    spec={'protocol':PROTOCOL,'nonce':secrets.token_hex(24),'job_id':session['slurm_job_id'],
        'gpu_uuid':session['gpu_uuid'],'source_identity':session['frozen_source_identity'],
        'label':label,'output':str(output),'ready':str(folder/'ready.json'),
        'ack':str(folder/'ack.json'),'deadline_unix_s':deadline,'wait_s':15}
    if kind!='connector':spec['kind']=kind
    completion_files(spec)
    atomic_new(folder/'spec.json',spec)
    return folder/'spec.json',spec


def bindings(spec):
    keys=('protocol','nonce','job_id','gpu_uuid','source_identity','label')
    if 'kind' in spec:keys+=('kind',)
    return {k:spec[k] for k in keys}


def transport_outputs(spec):
    assert spec['kind']=='known_data_transport'
    run=load(Path(spec['output'])/'run.json')
    assert run['gpu_uuid']==spec['gpu_uuid']
    assert run['numerical_source_identity']==spec['source_identity']
    assert run['status']=='known_data_transport_probe_passed'
    assert run['synthetic_payload'] is True and run['qualified_performance'] is False
    assert len(run['trials'])==6
    assert all(t['status']=='known_data_transport_passed' and len(t['layers'])==64 for t in run['trials'])
    return max(t['wall_end_unix_ns'] for t in run['trials'])


"""Inline into the frozen completion module; no GPU operations on import."""


def finite_outputs(spec, actor_pid=None):
    assert spec['kind'] == 'native_eager_finite_v1'
    output = Path(spec['output'])
    run = load(output / 'run.json')
    gate = load(output / 'eager_worker_capture_gate.json')
    cleanup = load(output / 'cleanup.json')
    assert run['status'] == 'functional_capture_complete_pair_review_pending'
    assert run['gpu_uuid'] == spec['gpu_uuid']
    assert run['frozen_source_identity'] == spec['source_identity']
    assert run['protocol'] == 'native_distinct_finite_functional_v1'
    assert run['payload_proof'] is True and run['metadata_only'] is False
    assert not run.get('cleanup_errors')
    assert gate['protocol'] == 'native_eager_client_and_drain_capture_v1'
    assert gate['role'] == run['role'] and gate['role'] in ('producer', 'consumer')
    assert gate['capture_count'] == 1 and not gate['active'] and not gate['range_active']
    assert not gate['errors'] and gate['post_client_finish_completed'] is True
    assert gate['actor_returned_without_exception'] is True
    assert gate['hooks_restored'] is True
    assert type(gate['actor_pid']) is int and gate['actor_pid'] > 1
    if actor_pid is not None:
        assert gate['actor_pid'] == actor_pid
    settings = gate['observed_engine_settings']
    assert settings['enforce_eager'] is True and settings['max_num_seqs'] == 1
    assert settings['dtype'] in ('torch.bfloat16', 'bfloat16') and settings['quantization'] is None
    assert gate['actual_kernel_placement_qualified'] is False
    assert gate['clean_timing_qualified'] is False and gate['serving_qualified'] is False
    assert cleanup['status'] == 'complete' and cleanup['distributed_initialized_after'] is False
    assert not cleanup['errors']
    requests = run['client']['requests']
    assert len(requests) == 2 and all(r['status'] == 'complete' for r in requests.values())
    assert run['post_client']['status'] == 'post_client_host_conditions_observed_GPU_validation_pending'
    assert run['scheduler_rows']
    stamp = gate['completed_unix_ns']
    assert type(stamp) is int and stamp > 0
    # Functional payload/reference agreement remains the paired reviewer's job.
    return stamp


def finite_complete(output, synchronize):
    spec = load(checked_path(os.environ[VARIABLE]))
    assert spec['protocol'] == PROTOCOL and spec['kind'] == 'native_eager_finite_v1'
    assert str(Path(output).resolve()) == spec['output']
    completed = finite_outputs(spec, os.getpid())
    started = time.time_ns()
    assert completed <= started
    synchronize()
    ended = time.time_ns()
    ready = dict(bindings(spec), actor_pid=os.getpid(),
        actor_start_ticks=live_identity(os.getpid())['start_ticks'],
        synchronize_started_unix_ns=started, synchronize_returned_unix_ns=ended,
        files={name:sha(Path(output)/name) for name in completion_files(spec)})
    atomic_new(checked_path(spec['ready']), ready)
    await_ack(spec, ready)


def transport_complete(output,synchronize):
    spec=load(checked_path(os.environ[VARIABLE]))
    assert spec['protocol']==PROTOCOL and spec['kind']=='known_data_transport'
    assert str(Path(output).resolve())==spec['output']
    completed=transport_outputs(spec)
    started=time.time_ns();assert completed<=started
    synchronize();ended=time.time_ns()
    ready=dict(bindings(spec),actor_pid=os.getpid(),
        actor_start_ticks=live_identity(os.getpid())['start_ticks'],
        synchronize_started_unix_ns=started,synchronize_returned_unix_ns=ended,
        files={name:sha(Path(output)/name) for name in completion_files(spec)})
    atomic_new(checked_path(spec['ready']),ready)
    await_ack(spec,ready)


def actor_complete(output,synchronize):
    spec_path=checked_path(os.environ[VARIABLE])
    spec=load(spec_path);assert spec['protocol']==PROTOCOL
    assert str(Path(output).resolve())==spec['output']
    run=load(Path(output)/'run.json');gate=load(Path(output)/'profiler_capture_gate.json')
    spans=load(Path(output)/'connector_host_spans.json');cleanup=load(Path(output)/'cleanup.json')
    assert run['gpu_uuid']==spec['gpu_uuid'] and run['source_identity']==spec['source_identity']
    assert run['status']=='native_model_functional_captured_pending_pair_review'
    assert len(run['trials'])==12 and all(t['status']=='functional_phase_passed' for t in run['trials'])
    assert gate['actor_pid']==spans['actor_pid']==os.getpid()
    assert gate['capture_count']==1 and not gate['active'] and not gate.get('diagnostic_close_errors')
    assert not spans.get('diagnostic_close_errors') and cleanup['status']=='complete'
    assert cleanup['distributed_initialized_after'] is False
    started=time.time_ns()
    assert max(t['completed_unix_ns'] for t in run['trials'])<=started
    assert gate['events'][0]['host_end_unix_ns']<=started
    synchronize();ended=time.time_ns()
    ready=dict(bindings(spec),actor_pid=os.getpid(),actor_start_ticks=live_identity(os.getpid())['start_ticks'],synchronize_started_unix_ns=started,
        synchronize_returned_unix_ns=ended,files={name:sha(Path(output)/name) for name in FILES})
    atomic_new(checked_path(spec['ready']),ready)
    await_ack(spec,ready)


def await_ack(spec,ready):
    deadline=min(time.monotonic()+spec['wait_s'],
        time.monotonic()+max(0,spec['deadline_unix_s']-time.time()))
    while not Path(spec['ack']).exists():
        if time.monotonic()>=deadline:raise TimeoutError('strict final ancestry acknowledgement missing')
        time.sleep(.01)
    checked_path(spec['ack'])
    ack=load(spec['ack'])
    assert all(ack[k]==v for k,v in bindings(spec).items())
    assert ack['actor_pid']==os.getpid() and ack['ready_sha256']==sha(spec['ready'])
    assert ack['final_sample_unix_ns']>=ready['synchronize_returned_unix_ns'] and ack['ack_unix_ns']>=ack['final_sample_unix_ns']


def inspect_ready(spec,sample,owned,seen_owned):
    path=checked_path(spec['ready'])
    if not path.exists():return None
    ready=load(path)
    assert all(ready[k]==v for k,v in bindings(spec).items()), 'completion identity differs'
    pid=ready['actor_pid'];assert type(pid) is int and pid>1
    assert owned(pid) is True, 'completion actor not verified alive and owned'
    assert live_identity(pid)['start_ticks']==ready['actor_start_ticks'], 'completion process identity changed'
    if spec.get('kind') in ('known_data_transport','native_eager_finite_v1') and pid not in seen_owned:
        # Keep the CUDA actor alive until NVML supplies positive ownership
        # evidence. The bounded actor wait fails if that evidence never arrives.
        return None
    assert pid in seen_owned, 'completion actor not verified alive and owned'
    assert all(v is True for v in sample['owned_ancestry'].values()), 'strict sample rejected'
    assert not sample.get('rejection')
    assert type(ready['synchronize_started_unix_ns']) is int
    assert type(ready['synchronize_returned_unix_ns']) is int
    assert ready['synchronize_started_unix_ns']<=ready['synchronize_returned_unix_ns']
    assert set(ready['files'])==set(completion_files(spec))
    for name,digest in ready['files'].items():
        target=Path(spec['output'])/name
        assert not target.is_symlink() and sha(target)==digest, 'completed output changed'
    if sample['unix_ns']<ready['synchronize_returned_unix_ns']:return None
    return ready


def acknowledge(spec_path,spec,ready,sample):
    ack=dict(bindings(spec),actor_pid=ready['actor_pid'],ready_sha256=sha(spec['ready']),
        final_sample_unix_ns=sample['unix_ns'],ack_unix_ns=time.time_ns())
    atomic_new(checked_path(spec['ack']),ack)
    return {'protocol':PROTOCOL,'spec':str(spec_path),'spec_sha256':sha(spec_path),
        'ready':spec['ready'],'ready_sha256':sha(spec['ready']),
        'ack':spec['ack'],'ack_sha256':sha(spec['ack']),
        'actor_pid':ready['actor_pid'],'final_sample_unix_ns':sample['unix_ns'],
        'scope':'Strict GPU measurement window through synchronized actor completion; subsequent process teardown is separate. No unknown/foreign sample exempted.'}


def verify(process,samples,session):
    assert process['actor_completion_required'] is True
    proof=process['monitor']['completion_boundary'];assert proof and proof['protocol']==PROTOCOL
    for name in ('spec','ready','ack'):
        path=checked_path(proof[name]);assert sha(path)==proof[name+'_sha256']
    spec=load(proof['spec']);ready=load(proof['ready']);ack=load(proof['ack'])
    assert spec['gpu_uuid']==session['gpu_uuid'] and spec['job_id']==session['slurm_job_id']
    assert spec['source_identity']==session['frozen_source_identity'] and spec['label']==process['label']
    assert process['actor_completion_spec']==proof['spec']
    assert spec['ready']==proof['ready'] and spec['ack']==proof['ack']
    command=process['command']
    assert Path(spec['output']).resolve()==Path(command[command.index('--output')+1]).resolve()
    assert all(ready[k]==ack[k]==v for k,v in bindings(spec).items())
    assert ready['actor_pid']==ack['actor_pid']==proof['actor_pid']
    assert ack['ready_sha256']==proof['ready_sha256']
    assert set(ready['files'])==set(completion_files(spec))
    for name,digest in ready['files'].items():assert sha(Path(spec['output'])/name)==digest
    if spec.get('kind')=='known_data_transport':
        assert process['actor_completion_kind']=='known_data_transport'
        assert transport_outputs(spec)<=ready['synchronize_started_unix_ns']
    elif spec.get('kind')=='native_eager_finite_v1':
        assert process['actor_completion_kind']=='native_eager_finite_v1'
        assert finite_outputs(spec,ready['actor_pid'])<=ready['synchronize_started_unix_ns']
    else:
        run=load(Path(spec['output'])/'run.json');gate=load(Path(spec['output'])/'profiler_capture_gate.json')
        spans=load(Path(spec['output'])/'connector_host_spans.json');cleanup=load(Path(spec['output'])/'cleanup.json')
        assert run['status']=='native_model_functional_captured_pending_pair_review'
        assert len(run['trials'])==12 and all(t['status']=='functional_phase_passed' for t in run['trials'])
        assert max(t['completed_unix_ns'] for t in run['trials'])<=ready['synchronize_started_unix_ns']
        assert gate['actor_pid']==spans['actor_pid']==ready['actor_pid']
        assert gate['events'][0]['host_end_unix_ns']<=ready['synchronize_started_unix_ns']
        assert cleanup['status']=='complete' and cleanup['distributed_initialized_after'] is False
    last=samples[-1]
    assert last['completion_actor_pid']==ready['actor_pid'] and last['completion_actor_owned'] is True
    assert last['completion_actor_start_ticks']==ready['actor_start_ticks'] and type(ready['actor_start_ticks']) is int
    assert last['completion_ready_sha256']==proof['ready_sha256']
    assert last['unix_ns']==ack['final_sample_unix_ns']==proof['final_sample_unix_ns']
    assert ready['synchronize_started_unix_ns']<=ready['synchronize_returned_unix_ns']<=last['unix_ns']<=ack['ack_unix_ns']
    assert any(v is True and (p==str(ready['actor_pid']) or
        s.get('process_identities',{}).get(p,{}).get('Tgid')==str(ready['actor_pid']))
        for s in samples for p,v in s['owned_ancestry'].items())
    assert all(not s.get('rejection') and all(v is True for v in s['owned_ancestry'].values()) for s in samples)
    return proof
