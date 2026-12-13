"""Terminal, archived R49 per-callback observations; full outer gate stays false."""
from pathlib import Path
from collections import Counter
import hashlib,importlib.util,json,sqlite3,subprocess,sys
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PARENT=REPO/'h200/20261212_job17061439_native_functional_c4096_eagerref_finite_eager_workers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def inspect_role(arm,role,files,reader,timeline_reader,closure_reader):
 base=PARENT/('eager_worker_'+arm)/'pair'/role
 semantic_path=base/'runs/finite/finite_semantic_modules.json';data=load(semantic_path)
 database=base/'profiles/eager_worker.sqlite';before=sha(database)
 helper_path=base/'environment/source_snapshots'/(files['scripts/h200_finite_eager_semantics.py']+'.py')
 assert sha(helper_path)==files['scripts/h200_finite_eager_semantics.py']
 helper=module('retained_v1_'+arm+'_'+role,helper_path)
 gate=load(base/'runs/finite/eager_worker_capture_gate.json')
 assert gate['semantic_collector_closed'] is True and gate['semantic_receipt_sha256']==sha(semantic_path)
 assert gate['actor_pid']==data['actor_pid'] and data['protocol']==helper.PROTOCOL=='native_finite_eager_module_NVTX_v1'
 collector=data['collector'];assert collector['hooks_removed'] and collector['open_range_count']==0 and collector['active_request'] is None
 assert collector['actual_loaded_collector_sha256']==files['scripts/h200_native_semantic_ranges.py']
 assert collector['finite_adaptor_sha256']==files['scripts/h200_finite_eager_semantics.py']
 assert collector['bindings']==data['installation']['bindings']
 for binding in collector['bindings']:
  source=Path(data['class_source_snapshots'][binding['class_source_sha256']])
  assert source==base/'runs/finite/finite_semantic_class_sources'/(binding['class_source_sha256']+'.py')
  assert sha(source)==binding['class_source_sha256']
 coverage=helper.coverage(collector,role);assert coverage==data['coverage'] and coverage['all_expected_callbacks_observed'] is False
 assert coverage['count_mismatches']==[dict(module='model',observed=0,expected=2 if role=='producer' else 126)]
 assert not coverage['failed_event_indices']
 timeline=timeline_reader.read(database,data['actor_pid'],'eager_worker_client_and_drain:'+role)
 connection=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True);connection.row_factory=sqlite3.Row
 try:
  connection.execute('PRAGMA query_only=ON')
  processes={r['globalPid']:r['pid'] for r in connection.execute('SELECT globalPid,pid FROM PROCESSES')}
  strings={r['id']:r['value'] for r in connection.execute('SELECT id,value FROM StringIds')}
  ranges=[]
  for raw in connection.execute('SELECT * FROM NVTX_EVENTS'):
   row=dict(raw);assert row['globalTid'] is not None
   owner=row['globalTid']&~0xffffff;assert owner in processes
   if processes[owner]!=data['actor_pid']:continue
   label=row.get('text') or strings.get(row.get('textId'))
   if label and label.startswith('h200_model/'):
    assert row['end'] is not None;row['resolved_text']=label;ranges.append(row)
  correlated=reader.correlate(collector['events'],ranges,timeline['selected_kernels'])
 finally:connection.close()
 diagnostics=helper.profile_diagnostics(database,data['actor_pid']);assert not diagnostics['blocking_diagnostics']
 closure=closure_reader.read(database,data['actor_pid'],'eager_worker_client_and_drain:'+role)
 assert sha(database)==before
 return dict(arm=arm,role=role,actor_pid=data['actor_pid'],database=str(database),database_sha256=before,
  semantic_receipt_sha256=sha(semantic_path),full_callback_coverage=coverage,
  observed_callback_launch_correlation=correlated,blocking_profiler_diagnostics=0,
  bidirectional_exported_launch_closure=closure,
  actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,
  clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)

def main():
 assert not (HERE/'results/inspection.json').exists()
 contracts=module('retained_terminal_gate',PREP/'outer_forward_review_preparation_17061439/contracts.py')
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True)
 accounting=contracts.terminal(raw,'17061439')
 sealer=module('retained_parent_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py')
 checker=module('retained_parent_archive',PREP/'allocation_closeout_16473859/review.py')
 expected=next(p for p in load(PREP/'final_handoff_17061439/results/handoff.json')['archives'] if p['root']==str(PARENT.relative_to(REPO)))
 proof,hashes=sealer.seal(PARENT,checker);assert proof==expected
 declaration=load(PREP/'source_epoch_preservation_0cc8_17061439/results/source_declaration.json');files=declaration['numerical_files']
 assert declaration['numerical_identity']=='0cc870847ff14b2fc332422382c35847f8aa1710529a83d8b75b34fcccede996'
 for name in ['h200_connector_timeline.py','h200_scope_index.py','h200_native_semantic_ranges.py']:
  assert sha(REPO/'scripts'/name)==files['scripts/'+name]
 sys.path.insert(0,str(REPO/'scripts'));import h200_connector_timeline
 reader_path=PREP/'outer_forward_review_preparation_17061439/semantic_launches.py'
 reader=module('current_callback_correlator',reader_path)
 closure_path=PREP/'outer_forward_launch_closure_preparation_17061439/launch_closure.py'
 closure=module('current_bidirectional_exported_closure',closure_path)
 source_sha={str(p):sha(p) for p in [Path(__file__),reader_path,closure_path]}
 rows=[]
 try:
  for arm in ['stock','green132','green112']:
   for role in ['producer','consumer']:
    result=inspect_role(arm,role,files,reader,h200_connector_timeline,closure);rows.append(result)
    (HERE/'results/inspection_progress.json').write_text(json.dumps(dict(status='partial_observations_only',rows=rows),indent=2)+'\n')
    print(arm,role,'callbacks',result['observed_callback_launch_correlation']['callbacks'],'empty core',len(result['observed_callback_launch_correlation']['required_callbacks_without_kernel_launch']),flush=True)
  assert all(sha(p)==h for p,h in hashes.items())
  assert all(sha(p)==h for p,h in source_sha.items())
 except BaseException as error:
  (HERE/'results/failure.json').write_text(json.dumps(dict(error=repr(error),completed_role_observations=len(rows),full_gate_remains_rejected=True),indent=2)+'\n');raise
 result=dict(status='archived_partial_callback_launch_observations_full_outer_gate_rejected',job_id='17061439',terminal_accounting=accounting,parent_strict_archive=proof,reader_sha256=source_sha,rows=rows,full_semantic_or_trace_admission=False,actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)
 (HERE/'results/inspection.json').write_text(json.dumps(result,indent=2)+'\n')
 (HERE/'analysis/report.md').write_text('# Retained R49 partial callback/launch observations\n\nRead-only inspection after all4terminal Slurmstates and exact parent archive seal. It correlates only the callbacks actually recorded in the archived v1 collector. The original missing outer model callback and rejected full coverage gate remain explicit in every role. No missing callback is synthesized or waived. See results/inspection.json for matched/empty/ambiguous/unmatched and exported bidirectional closure observations. These are intrusive partial observations, not full semantic/trace completeness, clean timing, serving, physical bytes or energy qualification.\n')
 print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
