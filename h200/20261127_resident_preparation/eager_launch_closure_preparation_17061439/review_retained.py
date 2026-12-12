"""Reproduce exported-record closure on six retained, sealed R48 captures."""
import datetime as dt,hashlib,importlib.util,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir());sys.path.insert(0,str(REPO/'scripts'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
 output=HERE/'results/retained_closure.json';assert not output.exists()
 reader=module('r49_launch_closure',HERE/'launch_closure.py')
 contracts=module('r49_accounting',PREP/'eager_semantic_review_preparation_17041196/contracts.py')
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17041196','-o','JobIDRaw,State,ExitCode'],text=True)
 contracts.terminal(raw,'17041196')
 archive=module('r49_retained_archive',PREP/'allocation_closeout_16473859/review.py')
 sealer=module('r49_retained_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py')
 parent=REPO/'h200/20261212_job17041196_native_functional_c4096_eagerref_finite_eager_workers'
 proof,hashes=sealer.seal(parent,archive)
 from h200_finite_eager_semantics import profile_diagnostics
 rows=[];started=time.monotonic()
 for arm in ('stock','green132','green112'):
  for role in ('producer','consumer'):
   base=parent/('eager_worker_'+arm)/'pair'/role
   gate=base/'runs/finite/eager_worker_capture_gate.json';actor=json.loads(gate.read_text())['actor_pid']
   database=base/'profiles/eager_worker.sqlite'
   closure=reader.read(database,actor,'eager_worker_client_and_drain:'+role)
   diagnostics=profile_diagnostics(database,actor)
   row=dict(arm=arm,role=role,actor_pid=actor,gate=str(gate),gate_sha256=sha(gate),closure=closure,diagnostics=diagnostics)
   rows.append(row)
   print(json.dumps(dict(arm=arm,role=role,closure_passed=closure['passed'],kernels=closure['actor_kernel_records'],APIs=closure['selected_kernel_launch_APIs'],diagnostic_keys=list(diagnostics))),flush=True)
 assert all(sha(path)==digest for path,digest in hashes.items())
 result=dict(status='six_retained_exported_record_closure_reviews_complete',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
  terminal_accounting=raw,archive=proof,rows=rows,elapsed_s=time.monotonic()-started,
  reviewer_sha256={p.name:sha(p) for p in (Path(__file__),HERE/'launch_closure.py')},
  input_files_unchanged=True,GPU_execution=False,trace_completeness_qualified=False,clean_timing_qualified=False,
  scope='Retained R48 record-closure reproduction only; actor CUDA/NVTX loss warnings still block trace-completeness claims. No new acquisition or scientific coverage credit.')
 output.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ('rows','archive','terminal_accounting')}))
if __name__=='__main__':main()
