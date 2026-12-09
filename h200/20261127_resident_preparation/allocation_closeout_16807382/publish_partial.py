"""Publish the audited R41 partial outcomes without touching sealed run inputs."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'request_identity_preparation_16775102/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',*sorted((PREP/'results').glob('R41_*.json'))]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'pipeline_review_16807382',PREP/'source_epoch_preservation_6133_16807382',PREP/'queue_watch_16807382',REPO/'h200/20261208_job16807382_locality_stage',PREP/'request_identity_preparation_16775102'):
    command+=['--root',root]
command+=['--message','H200 R41: preserve clock-rejected model pilot and monitor-rejected16Kphysical partial','--push']
run_tree(command,HERE/'results/publications/partial_review_publication.json',timeout_s=900)
