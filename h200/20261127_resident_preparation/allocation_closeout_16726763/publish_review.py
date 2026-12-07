"""Publish independently qualified R38 comparisons and their exact source evidence."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_clock_activation_16710860/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results'/name for name in ('campaign_progress.json','observer_io_wait_20261207.json')]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=[sys.executable,REPO/'scripts/checkpoint_h200.py']
for root in (HERE,PREP/'pipeline_review_16726763',PREP/'source_epoch_preservation_c35b_16726763',PREP/'queue_watch_16726763'):
    command+=['--root',root]
command+=['--message','H200 R38: independently verify native idle memory GEMM clock response','--push']
run_tree(command,HERE/'results/publications/review_publication.json',timeout_s=900)
