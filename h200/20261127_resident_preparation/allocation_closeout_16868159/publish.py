"""Publish reviewed R43 comparisons before sealing their evidence units."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0, str(PREP/'physical_first_preparation_16847329/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected = [PREP/'results/campaign_progress.json', *sorted((PREP/'results').glob('R43_*.json'))]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command = [sys.executable, REPO/'scripts/checkpoint_h200.py']
for root in (HERE, PREP/'physical_review_16868159', PREP/'source_epoch_preservation_3dde_16868159',
             PREP/'queue_watch_16868159', REPO/'h200/20261209_job16868159_locality_stage'):
    command += ['--root', root]
command += ['--message', 'H200 R43: independently verify complete16K/32K chunk1024 physical traffic pairs', '--push']
run_tree(command, HERE/'results/publications/physical_review_publication.json', timeout_s=900)
