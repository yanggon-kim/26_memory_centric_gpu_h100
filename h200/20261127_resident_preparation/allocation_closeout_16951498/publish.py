"""Publish reviewed R46 comparison and source before immutable unit seals."""
from pathlib import Path
import fcntl
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'compiler_prefill4096_preparation_16868159/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    subprocess.run(['git','add','-f','--',PREP/'results/campaign_progress.json'],check=True)
command=[sys.executable,'-B',REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'compiler_cache32K_review_preparation_16915213',PREP/'compiler_thermal_review_16951498',PREP/'source_epoch_preservation_576b_16951498',PREP/'queue_watch_16951498',PREP/'allocation_observer_16951498',REPO/'h200/20261211_job16951498_locality_stage'):
    command+=['--root',root]
command+=['--message','H200 R46: qualify32K whole/chunk4096 traffic and audit deliberate thermal stop','--push']
run_tree(command,HERE/'results/publications/review_publication.json',timeout_s=900)
