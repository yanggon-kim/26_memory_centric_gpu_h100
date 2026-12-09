"""Publish R42 exact source and CPU evidence before one guarded submission."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
subprocess.run(['git','add','-f','--',str(PREP/'results/campaign_progress.json')],check=True)
run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
    '--root',PREP/'monitor_spool_preparation_16807382',
    '--message','H200 R42: prepare32KrealKV connector attribution and conditional16Kphysical follow-up','--push'],
    HERE/'results/publications/source_publication.json',timeout_s=900)
