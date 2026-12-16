"""Finalize the failed publisher-only allocation after Slurm and watcher closure."""
import argparse,datetime as dt,hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='17187495'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def accounting(raw):
 rows=[s.split('|') for s in raw.splitlines() if s.strip()]
 assert {r[0] for r in rows}=={JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'} and len(rows)==4
 assert all(len(r)==7 and r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
 parent=next(r for r in rows if r[0]==JOB)
 tres=dict(x.split('=',1) for x in parent[6].split(',') if '=' in x)
 assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
 elapsed=int(parent[5]);assert elapsed>=0
 return dict(rows=rows,state=parent[1],exit_code=parent[2],start=parent[3],end=parent[4],elapsed_s=elapsed,allocated_gpu_count=2,allocated_gpu_hours=2*elapsed/3600)
def closed(d):
 c=d['cleanup'];assert c['cleanup_complete'] is True and not c['remaining_live_pids']
 assert d['status'] in ('partial_or_failed','remote_verified_after_closed_publisher','complete')
 assert d.get('returncode') is not None
 if d['status']=='remote_verified_after_closed_publisher':assert d['returncode']==0 and len(d['remote_commit'])==40

def plan(a):
 assert not Path('/proc/448803').exists(),'Live watcher owns its root; wait for terminal observation'
 roots=sorted(p for p in (REPO/'h200').glob('*_job'+JOB+'_*') if p.is_dir())
 assert len(roots)==8
 assert not any(list((p/'results').glob('archive_transfer_*.json')) for p in roots),'Never rewrite archived inputs'
 owner=REPO/'h200/20261215_job17187495_eager_owner'
 functional=REPO/'h200/20261215_job17187495_native_functional_c4096_eagerref_finite_eager_workers'
 outcome=load(owner/'results/outcome.json');assert outcome['status']=='partial_or_failed'
 assert not (functional/'transport').exists() and not (functional/'model').exists(),'This finalizer handles only pre-model publication failure'
 pubs=[]
 for i in (1,2,3):
  p=owner.with_name(owner.name+f'_publisher_{i:03d}')/'results/publication.json'
  d=load(p);closed(d)
  assert sha(p.parent.parent/'logs/publication.log')==d['log_sha256']
  pubs.append(dict(root=str(p.parent.parent.relative_to(REPO)),status=d['status'],returncode=d['returncode'],remote_commit=d.get('remote_commit'),receipt_sha256=sha(p)))
 assert [p['status'] for p in pubs]==['partial_or_failed','partial_or_failed','remote_verified_after_closed_publisher']
 assert all(x['stopped'] is True and x['blocked'] is None for x in load(owner/'results/functional_thermal_cleanup.json'))
 compile=[]
 for i in range(2):
  b=functional/f'gpu{i}'
  assert load(b/'results/current_process.json')['status']=='idle'
  d=load(b/'results/processes/flashinfer_compile_preflight.json');closed(d);assert d['returncode']==0
  p=b/'results/flashinfer_compile_preflight.json';c=load(p)
  assert c['status']=='isolated_sampling_extension_CPU_compile_passed' and c['GPU_execution'] is False and c['library_bytes']>0
  compile.append(dict(gpu=i,status=c['status'],library_bytes=c['library_bytes'],library_sha256=c['library_sha256'],receipt_sha256=sha(p),GPU_execution=False))
 declaration=load(PREP/'consumer_owner_preparation_17172525/private/results/activation.json')
 actual={str(p.relative_to(REPO)):sha(p) for f in ('scripts','configs','patches') for p in (REPO/f).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
 assert actual==declaration['numerical_files'] and len(actual)==358
 return owner,functional,dict(job_id=JOB,status='terminal_publication_failure_before_model_measurements',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),**a,run_roots=[str(p.relative_to(REPO)) for p in roots],publisher_receipts=pubs,compile_preflights=compile,numerical_identity=declaration['numerical_identity'],numerical_files_unchanged=True,model_measurements_started=False,clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,terminal_archive_complete=False,limitation='First and failure-closeout checkpoints exceeded300s in git commit. Git threads observed waiting on shared filesystem; exact root cause unproven. First two publishers stopped cleanly; third published retained owner failure.',next_required='Publish finalized metadata, strictly seal every closed input, validate staged-tree publisher in real repository, then activate a versioned owner repair and resubmit sequentially. Preserve accepted physical controls.')
def main(check):
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],text=True)
 owner,functional,summary=plan(accounting(raw))
 if check:print(json.dumps(dict(status='terminal_plan_validated_no_writes',summary=summary)));return
 out=PREP/('allocation_closeout_'+JOB);assert not out.exists(),'Inspect existing closeout rather than overwrite'
 out.mkdir();(out/'finalize.py').write_bytes(Path(__file__).read_bytes())
 write(out/'results/terminal_accounting.json',summary)
 (out/'analysis').mkdir();(out/'analysis/report.md').write_text('# Terminal publisher failure closeout\n\n'+json.dumps(summary,indent=2)+'\n')
 for root in (owner,functional):
  write(root/'results/terminal_case_manifest.json',summary)
  with (root/'analysis/report.md').open('a') as stream:stream.write('\n## Terminal accounting\n\n'+json.dumps(summary)+'\n')
 print(json.dumps(dict(status=summary['status'],allocated_gpu_hours=summary['allocated_gpu_hours'],run_roots=summary['run_roots'])))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');main(p.parse_args().check_only)
