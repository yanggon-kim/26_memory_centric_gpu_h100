"""Terminal evidence checkpoint using inactive staged-tree candidate; no GPU work."""
import datetime as dt,fcntl,hashlib,importlib.util,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='17187495'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
summary=load(PREP/'allocation_closeout_17187495/results/terminal_accounting.json')
assert summary['state']=='FAILED' and summary['model_measurements_started'] is False
assert not Path('/proc/448803').exists()
assert 'Ran 25 tests' in (HERE/'results/CPU_v3.log').read_text() and '\nOK\n' in (HERE/'results/CPU_v3.log').read_text()
raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State'],text=True)
assert all(row.split('|')[1] in ('FAILED','COMPLETED') for row in raw.splitlines() if row.strip())
roots=[REPO/p for p in summary['run_roots']]+[PREP/'allocation_closeout_17187495',PREP/'queue_watch_17187495',PREP/'closeout_preparation_17187495',PREP/'live_observer_17187495',HERE]
assert all(not list((r/'results').glob('archive_transfer_*.json')) for r in roots)
with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],cwd=REPO,text=True).strip(),'Preserve unrelated staged work for explicit review'
 path=PREP/'results/campaign_progress.json';m=load(path)
 assert m['current_job_id']==JOB and JOB not in m['closed_job_ids']
 snapshot={k:v for k,v in m.items() if k.startswith('current_') or k in ('next_job_id','next_job_state','next_scope','next_command')}
 m['R55_previous_display_aliases']=snapshot
 m['closed_job_ids'].append(JOB);m['closed_allocated_gpu_hours']+=summary['allocated_gpu_hours']
 m['R55_closeout']=summary;m['latest_closed_job_id']=JOB;m['last_closed_job_id']=JOB
 m['last_closed_outcome']=summary['status'];m['last_closed_evidence']=str((PREP/'allocation_closeout_17187495').relative_to(REPO))
 m.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),current_job_id=None,current_job_state='NONE',current_state='NONE',current_observed_state='NONE',current_allocation_active=False,current_allocation_running=False,current_allocated_gpu_count=0,current_queue_reason=None,current_requested_GPU_count=0,current_stage='terminal_publication_failure_closed_pending_archive',current_scope='No current allocation. Prepare and validate publisher repair before sequential two-H200 retry.',current_queue_watcher_status='terminal_exited',next_job_id=None,next_job_state='not_submitted',next_scope='Repair checkpoint publication then fresh consumer prerequisites/pilot/fixed cohort; producer penalty, GPU-event decoder latency, loaded serving and energy remain separate requirements.',next_command='python3 -B h200/20261127_resident_preparation/publisher_repair_17187495/review_checkpoint.py')
 for f in m['families']:
  if f['id'] in ('P3b','P5a'):
   f['active_attempt']=dict(job_id=JOB,status=summary['status'],model_measurements_started=False)
   f['next']='Validate publisher repair, seal this attempt and submit a fresh two-H200 prerequisite/pilot/fixed cohort. No unchanged retry or timing/serving admission.'
 path.write_text(json.dumps(m,indent=2)+'\n');subprocess.run(['git','add','--',str(path.relative_to(REPO))],cwd=REPO,check=True)
 with (REPO/'.git/h200_limitations.lock').open('a') as limitations:
  fcntl.flock(limitations,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (REPO/'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
   stream.write('\n\n## 2026-12-16: job17187495 publication timeout before model work\n\nTerminal Slurm parent/steps confirm FAILED1:0 after2117s with twoH200s (1.176111111111111GPUh). Exact accounting, source and closed receipts: h200/20261127_resident_preparation/allocation_closeout_17187495/results/terminal_accounting.json. Asset staging and both isolated CPU sampling-extension compiles passed; model/transport stages never started. First and failure-closeout git commit checkpoints exceeded300s; both process groups stopped cleanly. Git threads were observed waiting in cl_sync_io_wait; index-refresh overhead is a hypothesis, not proven root cause. Final owner checkpoint remotely verified e0eae00f807cfd98089c367c1c16b39e76d574a9. No decoder, producer, traffic, serving or energy result is admitted. An inactive staged-tree publisher candidate passed25CPU checks including full local-remote CLI publication; it retains staged-content scanning, parent/tree checks, atomic expected-parent ref update, push verification and positive cleanup. It preserves the configured Git-LFS post-commit hook and rejects executable pre-commit/message hooks requiring porcelain. Evidence/commands: h200/20261127_resident_preparation/publisher_repair_17187495. Resume only after a real terminal-evidence checkpoint, strict archives and versioned owner/source integration; preserve every original failure and accepted physical control.\n')
runner=HERE/'candidate_runner.py'
runner.write_text("import importlib.util,sys\nfrom pathlib import Path\np=Path(__file__).resolve().parent/'candidate/checkpoint_h200.py'\ns=importlib.util.spec_from_file_location('candidate_checkpoint',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\nm.PACKAGE=next(p for p in p.parents if (p/'.git').is_dir())\nm.main()\n")
receipt=PREP/'closeout_publication_17187495';(receipt/'results').mkdir(parents=True,exist_ok=False);(receipt/'logs').mkdir()
command=['/usr/bin/python3','-B',str(runner)]
for root in roots:command+=['--root',str(root)]
command+=['--message','H200 R55: retain publication failure, finalize terminal evidence and validate staged-tree checkpoint','--commit-protocol','staged_tree_v1','--push']
write=dict(status='real_terminal_checkpoint_pending',CPU_tests=25,candidate_sha256=sha(HERE/'candidate/checkpoint_h200.py'),command=command,GPU_execution=False,canonical_source_changed=False)
(HERE/'results/real_checkpoint_intent.json').write_text(json.dumps(write,indent=2)+'\n')
spec=importlib.util.spec_from_file_location('bounded_checkpoint',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(command,receipt/'results/closeout.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ('status','returncode','cleanup_complete','remaining_pids')}))
