"""Publish an unactivated CPU component; no GPU launch."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_clock_activation_16710860/candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
subprocess.run(['git','add','-f','--',str(PREP/'results/campaign_progress.json'),str(PREP/'results/R38_final_handoff.json'),str(PREP/'results/R38_safe_ff_pull.json'),str(PREP/'results/R38_closeout_archive_process.json')],check=True)
run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,'--message','H200 R39: freeze actual-model clock pilot and8Kchunk1024physical comparison','--push'],HERE/'results/publications/launch_source_publication.json',timeout_s=900)
