"""Publish the reviewed R45 traffic comparison and scoped compiler failure."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0, str(PREP/'compiler_prefill4096_preparation_16868159/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'], text=True).strip()
subprocess.run(['git','add','-f','--',str(PREP/'results/campaign_progress.json')], check=True)
command = [sys.executable, REPO/'scripts/checkpoint_h200.py']
for root in (HERE, PREP/'compiler_repair16K_review_preparation_16891958',
    PREP/'compiler_partial_review_16915213', PREP/'source_epoch_preservation_707c_16915213',
    PREP/'queue_watch_16915213', PREP/'live_observations_16915213',
    REPO/'h200/20261210_job16915213_locality_stage'):
    command += ['--root', root]
command += ['--message', 'H200 R45: qualify16K chunk4096 traffic and retain native compiler SIGSEGV', '--push']
run_tree(command, HERE/'results/publications/review_publication.json', timeout_s=900)
