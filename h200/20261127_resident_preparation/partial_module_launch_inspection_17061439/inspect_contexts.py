"""Observed context of recorded model-marked launches; full coverage still false."""
from pathlib import Path
from collections import Counter
import hashlib,importlib.util,json,subprocess,sys
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 assert not (HERE/'results/contexts.json').exists()
 contracts=module('retained_context_terminal',PREP/'outer_forward_review_preparation_17061439/contracts.py')
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True);contracts.terminal(raw,'17061439')
 data=load(HERE/'results/inspection.json');source=sha(HERE/'results/inspection.json')
 assert data['status']=='archived_partial_callback_launch_observations_full_outer_gate_rejected' and data['full_semantic_or_trace_admission'] is False
 kernel_path=PREP/'eager_kernel_review_preparation_16951498/read_kernels.py';kernel_reader=module('retained_engine_context_reader',kernel_path)
 sys.path.insert(0,str(REPO/'scripts'));import h200_connector_timeline
 rows=[]
 for row in data['rows']:
  database=Path(row['database']);assert sha(database)==row['database_sha256']
  timeline=h200_connector_timeline.read(database,row['actor_pid'],'eager_worker_client_and_drain:'+row['role'])
  correlation=row['observed_callback_launch_correlation']
  assert not correlation['launch_ambiguous_kernel_rowids'] and not correlation['required_callbacks_without_kernel_launch']
  missing=set(correlation['launch_unmatched_kernel_rowids'])
  selected=timeline['selected_kernels'];marked=[k for k in selected if k['event_rowid'] not in missing]
  assert len(marked)==sum(correlation['launch_count_by_innermost_category'].values())
  assert len(selected)-len(marked)==len(missing)
  actual=Counter(k.get('greenContextId') or 0 for k in marked)
  unmatched=Counter(k.get('greenContextId') or 0 for k in selected if k['event_rowid'] in missing)
  base=database.parent.parent;run=load(base/'runs/finite/run.json')
  assert run['hardware']['sm_count']==132 and run['gpu_uuid']==run['hardware']['uuid']
  grant=132;context=0;engine_context=None
  if row['role']=='consumer' and row['arm']!='stock':
   green=load(base/'runs/finite/eager_decoder_green.json')
   grant=132 if row['arm']=='green132' else 112
   assert green['requested_sm_count']==green['allocation']['actual_sm_count']==grant
   assert green['gpu_uuid']==run['gpu_uuid']
   context=green['allocation']['green_context_id'];assert context>0
   engine_context=kernel_reader.read(database,row['actor_pid'],run,green)
   assert engine_context['status']=='structural_worker_step_context_agreement'
  assert set(actual)=={context}
  assert sha(database)==row['database_sha256']
  result=dict(arm=row['arm'],role=row['role'],gpu_uuid=run['gpu_uuid'],actor_pid=row['actor_pid'],
   recorded_model_marked_kernel_count=len(marked),matched_context_ids=dict(actual),observed_grant_SM_count=grant,
   grant_scope='Driver-reported Green Context grant' if context else 'Default context on132SMphysicaldevice',
   matched_model_marked_context_agreement=True,unattributed_kernel_count=len(missing),unattributed_context_ids=dict(unmatched),
   engine_call_context_observations=engine_context,original_full_callback_gate_passed=False,
   actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,clean_timing_qualified=False,serving_qualified=False)
  rows.append(result)
  print(row['arm'],row['role'],'model-marked',len(marked),'context',dict(actual),'grant',grant,'unattributed',dict(unmatched),flush=True)
 assert sha(HERE/'results/inspection.json')==source
 result=dict(status='partial_model_marked_context_observations_outer_gate_still_rejected',source_inspection_sha256=source,reader_sha256={str(p):sha(p) for p in [Path(__file__),kernel_path,REPO/'scripts/h200_connector_timeline.py']},rows=rows,full_semantic_or_trace_admission=False,clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)
 (HERE/'results/contexts.json').write_text(json.dumps(result,indent=2)+'\n')
 with (HERE/'analysis/report.md').open('a') as f:
  f.write('\nAll6partial inspections have0empty recorded core callbacks,0ambiguous innermost range matches,0blocking profiler diagnostics and positive bidirectional closure for exported API/kernel records. This does not repair missing callbacks or prove simultaneous API/kernel loss absent.\n\n| Arm | Role | Model-marked matched kernels | Matched context | Context grant SMs | Unattributed kernels |\n|---|---|---:|---|---:|---:|\n')
  for r in rows:f.write('| '+r['arm']+' | '+r['role']+' | '+str(r['recorded_model_marked_kernel_count'])+' | '+str(r['matched_context_ids'])+' | '+str(r['observed_grant_SM_count'])+' | '+str(r['unattributed_kernel_count'])+' |\n')
  f.write('\nEvery recorded model-marked kernel uses the expected context in its own actor/capture; Green grants132/112are verified from its bound driver allocation. This is an observation about recorded, marked kernels only. Unattributed kernels and the missing outer model callback remain unresolved; full decoder/model/trace qualification remains false. Engine-call context observations are retained separately and do not turn intrusive host spans into clean latency or goodput.\n')
if __name__=='__main__':main()
