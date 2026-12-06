"""Publish independently qualified R37 comparisons and their exact source evidence."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'selected_prefill16k_preparation_16698221/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results'/name for name in ('campaign_progress.json','allocation_started_16710860.json','allocation_staging_16710860.json')]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'pipeline_review_16710860',PREP/'source_epoch_preservation_f3cbd_16710860',PREP/'queue_watch_16710860'):
    command+=['--root',root]
command+=['--message','H200 R37: independently qualify 16K eager contention and 32K physical prefill','--push']
run_tree(command,HERE/'results/publications/review_publication.json',timeout_s=900)
