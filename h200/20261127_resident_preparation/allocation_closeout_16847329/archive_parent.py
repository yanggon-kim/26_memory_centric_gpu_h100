"""Seal terminal R42 partial parent; receipt publisher uses separate handoff."""
from pathlib import Path
import json
import subprocess
import sys
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE.parent/'connector_review_16847329'))
import contracts as C
raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',C.JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
C.terminal(raw)
root=REPO/'h200/20261209_job16847329_connector32K'
assert C.load(root/'results/terminal_closeout.json')['status']=='terminal_preempted_partial_closed_for_preservation'
receipt=C.load(HERE/'results/publications/terminal_parent_preservation.json')
assert receipt['status']=='completed' and receipt['returncode']==0 and receipt['cleanup_complete'] and not receipt['remaining_pids']
assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
assert not list((root/'results').glob('archive_transfer_*.json'))
sys.path.insert(0,str(REPO/'scripts'))
from h200_sealed_handoff import archive_and_handoff
handoff=archive_and_handoff(root.resolve(),max_source_bytes=3*1024**3,timeout_s=900)
with (HERE/'results/parent_archive_handoff.json').open('x') as f:json.dump(dict(status='parent_partial_archive_and_separate_receipt_publication_completed',root=str(root),handoff=str(handoff)),f,indent=2);f.write('\n')
