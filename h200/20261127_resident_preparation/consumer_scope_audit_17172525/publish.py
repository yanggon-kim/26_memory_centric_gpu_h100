"""Record a retained-scope limitation and publish the CPU audit only."""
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
path=HERE/'results/audit.json'
result=json.loads(path.read_text())
assert result['status']=='retained_timestamp_and_transport_source_audit_only'
assert not result['original_clock_rejection_changed'] and not result['clean_timing_qualified'] and not result['GPU_execution']
with (REPO/'.git/h200_checkpoint.lock').open('a') as checkpoint:
    fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    manifest=PREP/'results/campaign_progress.json'
    data=json.loads(manifest.read_text());assert data['current_job_id']=='17172525'
    data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_retained_consumer_scope_audit']=dict(root=str(HERE.relative_to(REPO)),source_job='17093091',
        status=result['status'],evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        all12_send_completions_observed_before_post_prompt=True,original_clock_rejection_changed=False,
        clean_timing_qualified=False,serving_qualified=False,GPU_execution=False,
        next='After current control, prospectively declare and bound a separate consumer-only post-prompt host-call pilot on two allocatedH200s; retain producer clock rejection and all applicable original gates. No unchanged joint-pilot retry or performance admission from this timestamp audit.')
    central=REPO/'docs/h200_measurement_limitations_20261125.md'
    note=('\n## 2026-12-15: retained consumer scope remains diagnostic, not joint timing qualification\n\n'
        'A timestamp/source audit of R51job17093091 finds all12 timed requests observed synchronized producer send completion '
        'before consumer post-prompt decode; consumer clocks passed while producer clocks failed. '
        'Evidence and command: '+str(HERE.relative_to(REPO))+'/audit.py, results/audit.json and analysis/report.md. '
        'This does not repair the original producer-clock rejection or establish3acquisition/10trial statistics, '
        'timed-kernel restriction coverage, clean GPU-step latency, TTFT, goodput or energy. '
        'No current allocation/source change or GPU execution occurred. '
        'Resume: finish current physical control; prospectively declare a bounded consumer-only post-prompt host-call pilot '
        'with complete transfer/placement/output/source/isolation/clock gates before any separate quantitative acquisition. '
        'Producer/connector penalty and end-to-end goodput remain separate required work.\n')
    with (REPO/'.git/h200_limitations.lock').open('a') as limitations:
        fcntl.flock(limitations,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with central.open('a') as stream:stream.write(note)
    manifest.write_text(json.dumps(data,indent=2)+'\n')
    subprocess.run(['git','add','--',str(manifest.relative_to(REPO)),str(central.relative_to(REPO))],check=True)
receipt=PREP/'consumer_scope_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('consumer_scope_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
outcome=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: audit retained post-transfer consumer scope; retain original joint-clock rejection','--push'],
    receipt/'results/audit.json',timeout_s=600,grace_s=5)
assert outcome['status']=='completed' and outcome['returncode']==0 and outcome['cleanup_complete'] and not outcome['remaining_pids']
print(json.dumps({k:outcome[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
