"""Publish the audited R39 partial outcomes without touching sealed run inputs."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_model_clock_preparation_16726763/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',*sorted((PREP/'results').glob('R39_*.json'))]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'pipeline_review_16751742',PREP/'source_epoch_preservation_7d56_16751742',PREP/'queue_watch_16751742',REPO/'h200/20261207_job16751742_locality_stage'):
    command+=['--root',root]
command+=['--message','H200 R39: preserve startup timeouts and rejected NCU evidence with strict archive audit','--push']
run_tree(command,HERE/'results/publications/partial_review_publication.json',timeout_s=900)
