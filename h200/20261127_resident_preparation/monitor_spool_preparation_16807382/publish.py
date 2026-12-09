"""Publish the explicit monitor-spool candidate and CPU evidence before GPU use."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'request_identity_preparation_16775102/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',PREP/'results/R41_final_handoff.json',PREP/'results/R41_safe_ff_pull.json',PREP/'results/R41_closeout_archive_process.json']
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
    '--message','H200: add explicit node-local monitor spool with strict stopped-writer publication','--push'],
    HERE/'results/publications/CPU_preparation.json',timeout_s=900)
