"""Publish the audited R42 partial outcomes without touching sealed run inputs."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'connector32K_preparation_16807382/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',*sorted((PREP/'results').glob('R42_*.json'))]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'connector_review_16847329',PREP/'source_epoch_preservation_722b_16847329',PREP/'queue_watch_16847329',REPO/'h200/20261209_job16847329_locality_stage'):
    command+=['--root',root]
command+=['--message','H200 R42: verify32Kfunctional and preserve preempted five-arm16Ktraffic partial','--push']
run_tree(command,HERE/'results/publications/partial_review_publication.json',timeout_s=900)
