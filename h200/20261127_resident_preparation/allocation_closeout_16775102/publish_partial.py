"""Publish the audited R40 partial outcomes without touching sealed run inputs."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'serialized_startup_preparation_16751742/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',*sorted((PREP/'results').glob('R40_*.json'))]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'pipeline_review_16775102',PREP/'source_epoch_preservation_579b_16775102',PREP/'queue_watch_16775102',REPO/'h200/20261208_job16775102_locality_stage'):
    command+=['--root',root]
command+=['--message','H200 R40: qualify8Kwhole/chunk1024physical totals and preserve rejected priming helper','--push']
run_tree(command,HERE/'results/publications/partial_review_publication.json',timeout_s=900)
