"""Publish inactive future pilot/cohort source without promoting or launching it."""
import datetime
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
proposal=json.loads((HERE/'results/source_proposal.json').read_text())
assert proposal['status']=='CPU_checked_inactive_consumer_pilot_and3x10_candidate_not_integrated'
assert proposal['CPU_tests']==36 and not proposal['GPU_execution'] and not proposal['activated'] and not proposal['submitted']
assert proposal['canonical_numerical_changes']==[] and not proposal['original_joint_clock_gate_changed']
assert hashlib.sha256((HERE/'logs/CPU_v2.log').read_bytes()).hexdigest()==proposal['CPU_log_sha256']
for path,digest in proposal['candidate_additions'].items():
    assert hashlib.sha256((HERE/'candidate'/Path(path).name).read_bytes()).hexdigest()==digest
with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
    fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json';data=json.loads(path.read_text())
    assert data['current_job_id']=='17172525' and data['current_source_identity_expected']==proposal['canonical_numerical_identity']
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_consumer_quant_candidate']=dict(root=str(HERE.relative_to(REPO)),status=proposal['status'],
        CPU_tests=36,candidate_modules=5,projected_numerical_files=358,
        projected_numerical_identity=proposal['projected_numerical_identity'],canonical_numerical_changes=[],
        GPU_execution=False,activated=False,submitted=False,quantitative_controller_inactive_candidate_implemented=True,
        original_joint_clock_gate_changed=False,full_campaign_scope_preserved=True,
        prerequisites=proposal['prerequisites'],final_admission_required=proposal['final_admission_required'])
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    note=('\n### Follow-up: quantitative consumer-component candidate remains unvalidated on GPUs\n\n'
        'The earlier three-module CPU preparation is preserved. A separate five-module inactive proposal now includes '
        'a fixed3acquisition/10trial controller and independent statistics, with36CPU tests including the actual '
        'complete358-file source guard. Evidence, commands and exact hashes: '+str(HERE.relative_to(REPO))+
        '/results/source_proposal.json and analysis/report.md. Canonical source353/current job17172525 are unchanged. '
        'No source promotion, additional allocation or GPU execution occurred. Owner/thermal/deadline and per-worker '
        'cache/session integration, fresh same-allocation full64dualHF/realKV/placement proofs and a new prospective '
        'bounded pilot remain prerequisites. The original joint producer-clock rejection remains unchanged; '
        'this protocol can assess only post-transfer eager consumer host calls and rejects the producer-penalty question. '
        'Terminal/archive/actual-placement/instrumentation assessment still precedes any performance admission. '
        'Producer/connector breakdown, GPU-event decoder latency, loaded TTFT/goodput and energy remain required.\n')
    with (REPO/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with central.open('a') as stream:stream.write(note)
    path.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(path.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
receipt=PREP/'consumer_quant_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('consumer_quant_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: prepare inactive consumer post-transfer pilot and3x10 cohort;36CPU checks','--push'],
    receipt/'results/candidate.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
