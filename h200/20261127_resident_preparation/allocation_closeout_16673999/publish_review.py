"""Publish the completed terminal R35 review and explicitly selected CPU units."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
PREP = HERE.parent
sys.path.insert(0,str(PREP/'publication_recovery_16636550/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
subprocess.run(['git','add','-f','--',
    str(PREP/'results/campaign_progress.json'),
    str(PREP/'results/allocation_started_16673999.json')],check=True)
roots = [PREP/name for name in (
    'pipeline_review_16673999','source_epoch_preservation_14424_16673999',
    'allocation_closeout_16673999','nvidia_curve_handoff_16673999',
    'queue_watch_16673999','producer_phase_protocol_audit_16673999',
    'producer_compute_phase_preparation_16673999')]
command = [sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in roots:
    command += ['--root',root]
command += ['--message','H200 R35: verify 16K prefill traffic; retain clock-rejected contention and source evidence','--push']
run_tree(command,HERE/'results/publications/review_publication.json',timeout_s=900)
