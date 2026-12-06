"""Publish the concrete R38 source/CPU protocol before its one sequential submission."""
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
from publication import run_tree
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results'/name for name in ('campaign_progress.json','R37_final_handoff.json','R37_safe_ff_pull.json','R37_closeout_archive_process.json')]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
    '--message','H200 R38: activate bounded native producer-clock diagnostic after qualified controls','--push'],
    HERE/'results/publications/source_publication.json',timeout_s=900)
