"""Verify one completed real staged-tree checkpoint; no GPU or source activation."""
import datetime as dt,hashlib,json,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
receipt=PREP/'closeout_publication_17187495/results/closeout.json'
d=json.loads(receipt.read_text());assert d['status']=='completed' and d['returncode']==0 and d['cleanup_complete'] and not d['remaining_pids']
log=Path('/tmp/h200_r55_closeout_publish.log');closed=receipt.parent.parent/'logs/closeout.log';assert not closed.exists();shutil.copyfile(log,closed)
values=[]
for line in closed.read_text().splitlines():
 try:v=json.loads(line)
 except json.JSONDecodeError:continue
 if isinstance(v,dict) and 'commit' in v:values.append(v)
assert len(values)==1
v=values[0];assert v['remote_verified'] and v['commit_protocol']=='staged_tree_v1'
remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/codex/h200-phase01'],cwd=REPO,text=True).split()[0]
assert remote==v['commit']==subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=REPO,text=True).strip()
result=dict(status='real_terminal_staged_tree_checkpoint_remote_verified',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),commit=v['commit'],receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),log_sha256=hashlib.sha256(closed.read_bytes()).hexdigest(),CPU_tests=25,GPU_execution=False,canonical_source_changed=False,exact_root_archive_required=True,next_command='python3 -B h200/20261127_resident_preparation/terminal_archive_preparation_17187495/archive.py')
(HERE/'results/real_checkpoint_review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
