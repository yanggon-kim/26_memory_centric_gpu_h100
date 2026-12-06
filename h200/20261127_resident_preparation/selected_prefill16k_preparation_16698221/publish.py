"""Publish the complete R37 candidate before the one-shot Slurm guard."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
checks=json.loads((HERE/'candidate/results/CPU_checks.json').read_text())
assert checks['status']=='passed' and checks['tests']>=66
protocol=json.loads((HERE/'results/protocol.json').read_text())
protocol.update(numerical_identity=checks['numerical_identity'],CPU_checks_passed=checks['tests'],
    submission_authority='candidate/results/submission.json is authoritative after one-shot submit')
(HERE/'results/protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
selected=[REPO/'h200/20261127_resident_preparation/results'/name for name in
          ('R36_final_handoff.json','R36_safe_ff_pull.json','R36_closeout_archive_process.json')]
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
run_tree(['/usr/bin/python3','-B',REPO/'scripts/checkpoint_h200.py','--root',HERE,
    '--message','H200 R37: retain qualified 4K; prepare 16K contention and distinct selected-only 32K captures','--push'],
    HERE/'results/publications/source_publication.json',timeout_s=900)
