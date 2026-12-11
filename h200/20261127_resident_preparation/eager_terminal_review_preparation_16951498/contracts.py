"""Read-only future terminal/source/process contracts. No scheduler work on import."""
import hashlib
import json
from pathlib import Path
import subprocess

TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY',
          'NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())


def terminal(raw,job):
    assert job.isdigit()
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows)==4 and {row[0] for row in rows}=={job,job+'.batch',job+'.extern',job+'.0'}
    assert all(len(row)>=3 and row[1].split()[0].rstrip('+') in TERMINAL for row in rows)
    return rows


def terminal_before_read(job,reader):
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',job,
        '-o','JobIDRaw,State,ExitCode'],text=True)
    accounting=terminal(raw,job)
    return reader(accounting)


def source_contract(declaration,actual,private):
    assert declaration['status']=='activated_for_future_submission'
    assert declaration['preceding_job']=='16951498'
    assert len(actual)==342 and actual==declaration['numerical_files']
    assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==declaration['numerical_identity']
    assert len(private)==3 and private==declaration['orchestration_files']
    return declaration['numerical_identity']


def closed_monitor(process,session,root):
    assert session['monitor_spool_protocol']=='node_local_jsonl_v1'
    monitor=process['monitor'];assert monitor['failure'] is None
    path=Path(monitor['source'])
    assert path==root/'results/monitors'/(process['label']+'.jsonl')
    publication=monitor['publication']
    assert publication['protocol']=='node_local_jsonl_v1'
    assert publication['status']=='closed_writer_bytes_verified' and publication['writer_stopped_before_copy'] is True
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace'])/'monitor_spool')
    assert path.is_file() and not path.is_symlink()
    assert path.stat().st_size==publication['bytes']>0 and sha(path)==publication['sha256']
    samples=[json.loads(line) for line in path.read_text().splitlines()]
    assert samples and any(row['pids'] for row in samples)
    for row in samples:
        assert row['gpu_uuid']==session['gpu_uuid'] and not row.get('rejection')
        assert all(type(pid) is int and pid>0 for pid in row['pids'])
        assert set(row['owned_ancestry'])=={str(pid) for pid in row['pids']}
        assert all(value is True for value in row['owned_ancestry'].values())
    return samples


def process_contract(root,session,files,job,cutoff,label,entry,expected_command,output,
                     *,require_completion=False,verify_completion=None):
    root=Path(root);path=root/'results/processes'/(label+'.json');process=load(path)
    assert process['label']==label and process['status']=='complete' and process['exit_code']==0
    assert type(process['pid']) is int and process['pid']>1
    assert session['slurm_job_id']==job
    assert process['source_freeze_identity']==session['frozen_source_identity']
    allocation=process['allocation_verification']
    assert allocation['job_id']==job and allocation['state']=='RUNNING'
    assert allocation['hostname']==session['expected_hostname']
    assert 0<allocation['effective_launch_cutoff_unix_s']<=cutoff
    scripts={Path(name).name:digest for name,digest in files.items()
        if Path(name).parent==Path('scripts') and Path(name).suffix=='.py'}
    assert process['script_sha256']==scripts
    assert process['actual_loaded_supervisor_source_sha256']==files['scripts/h200_session.py']
    for name,digest in scripts.items():
        assert sha(root/'environment/source_snapshots'/(digest+'.py'))==digest
    command=process['command'];assert command==list(map(str,expected_command))
    assert command.count(str(Path(session['frozen_source_root'])/'scripts'/entry))==1
    assert command.count('--gpu-uuid')==1 and command[command.index('--gpu-uuid')+1]==session['gpu_uuid']
    assert command.count('--output')==1 and command[command.index('--output')+1]==str(output)
    log=root/'logs'/(label+'.log');assert sha(log)==process['log_sha256']
    idle=root/'results/idle_checks'/(label+'.json');idle_value=load(idle)
    assert idle_value['passed'] is True and idle_value['required_idle_s']>=10
    samples=closed_monitor(process,session,root)
    if require_completion:
        assert process.get('actor_completion_required') is True and verify_completion is not None
    if process.get('actor_completion_required'):
        assert verify_completion is not None
        verify_completion(process,samples,session)
    return dict(process=str(path),process_sha256=sha(path),log=str(log),log_sha256=sha(log),
        monitor=str(Path(process['monitor']['source'])),monitor_sha256=sha(process['monitor']['source']),
        idle_check=str(idle),idle_sha256=sha(idle),samples=len(samples),
        actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,
        scope='Closed process/source/allocation/monitor contract only; output/reference/payload/drain, actual kernel coverage, strict archive and terminal admission remain separate.')
