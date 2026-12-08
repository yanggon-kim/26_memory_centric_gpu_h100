"""Publish the CPU-validated serialized startup candidate before one submission."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results/campaign_progress.json',PREP/'results/R40_final_handoff.json',PREP/'results/R40_safe_ff_pull.json',PREP/'results/R40_closeout_archive_process.json']
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
    '--message','H200 R41: validate request identity mapping and prepare16Kphysical comparison','--push'],HERE/'results/publications/source_publication.json',timeout_s=900)
