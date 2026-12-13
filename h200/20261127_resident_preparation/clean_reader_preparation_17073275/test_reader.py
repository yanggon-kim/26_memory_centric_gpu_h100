"""Synthetic CPU artifact fixtures only; never retained as GPU measurements."""
from pathlib import Path
import copy,hashlib,importlib.util,json,sys,tempfile,time,unittest
HERE=Path(__file__).resolve().parent;REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
p=HERE/'candidate/h200_review_eager_worker_host.py';spec=importlib.util.spec_from_file_location('reader_CPU',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from h200_native_pd_contract import request_id
from native_finite_review import validate_queries


def fixture(role='consumer',mode='pilot',arm='stock'):
 files={'scripts/h200_eager_worker_host_role.py':'CPU_actor_SHA','scripts/worker_host_clock.py':'CPU_clock_SHA'}
 refs=[dict(source='CPU_reference_'+str(i),source_sha256='CPU_sha_'+str(i),HF_reference='CPU_HF_'+str(i),HF_reference_sha256='CPU_HF_sha_'+str(i)) for i in range(2)]
 requests=[dict(prompt_token_ids=[i]*4096,expected_output_ids=[100*i]+list(range(1,64))) for i in range(2)]
 proof=dict(job_id='CPU_job',allocated_GPU_UUIDs=['GPU_CPU_producer','GPU_CPU_consumer'],numerical_identity='CPU_source',numerical_files=files,arm=arm,versions={'CPU_fixture':True},optional_dependencies={'CPU_fixture':True},requests=requests,references=refs,engine_settings={'CPU_fixture':True},effective_native_transport={r:{'CPU_fixture':True} for r in ('producer','consumer')})
 timed=3 if mode=='pilot' else 10
 pair=dict(protocol=m.PROTOCOL,synthetic_payload=False,job_id='CPU_job',consumer_control=arm,mode=mode,acquisition=0,warmup_trials=3,timed_trials=timed,context=4096,generated_tokens=64,host='127.0.0.1',request_prefix='CPU_fixture',deadline_unix_s=10.,roles={r:dict(port=42001+i,gpu_uuid='GPU_CPU_'+r) for i,r in enumerate(('producer','consumer'))},documents=[dict(document_index=i,reference_run=r['source'],reference_run_sha256=r['source_sha256'],strict_HF_reference=r['HF_reference'],strict_HF_reference_sha256=r['HF_reference_sha256']) for i,r in enumerate(refs)])
 target='producer' if role=='stock' else role
 hardware=dict(uuid=pair['roles'][target]['gpu_uuid'],name='H200 CPU fixture',sm_count=132,l2_bytes=60*1024**2,power_limit_w=700,sm_clock_mhz=1980,memory_clock_mhz=1593)
 settings=dict(enforce_eager=True,max_num_seqs=1,dtype='bfloat16',quantization=None)
 run=dict(protocol=m.PROTOCOL,status='complete_pending_independent_review',current_trial=None,job_id='CPU_job',source_identity='CPU_source',versions=proof['versions'],optional_dependencies=proof['optional_dependencies'],request_accounting_source_sha256={'CPU_fixture':'source'},consumer_control=arm,mode=mode,acquisition=0,warmup_trials=3,timed_trials=timed,role=role,gpu_uuid=hardware['uuid'],hardware=hardware,observed_engine_settings=settings,actual_loaded_actor_sha256=files['scripts/h200_eager_worker_host_role.py'],clean_timing_qualified=False,serving_qualified=False,transfer_drain_qualified=False,decoder_GPU_event_ms=None,end_to_end_goodput=None,primary_J_per_token=None,pair_sha256='CPU_pair_SHA',cleanup_completed_unix_ns=1000000000,trials=[])
 for trial in range(3+timed):
  for document in range(2):
   t=100000+10000*(trial*2+document);warm=trial<3;expected=requests[document]['expected_output_ids']
   marker=('w' if warm else 't')+str(trial)+'_d'+str(document)
   rid=request_id(pair['request_prefix']+'_'+marker,pair['host'],42001,pair['host'],42002)
   count=63 if role=='consumer' else 1;steps=[];queries=[]
   for i in range(count):
    before=t+60+20*i if role=='consumer' else t+20
    final=i==count-1;wanted=expected[1:i+2] if role=='consumer' else expected[:1]
    steps.append(dict(start_unix_ns=before,end_unix_ns=before+10,host_elapsed_ns=10,computed_before=0 if i==0 else 4096+i,computed_after=4097+i if role=='consumer' else 4096,logical_input_queries=1 if role=='consumer' else 4096,phase=('handoff_first_query' if i==0 else 'post_prompt_decode') if role=='consumer' else 'prefill_and_first_token',returned_requests=[dict(request_id=rid,output_ids=[wanted],num_cached_tokens=4096 if role=='consumer' else 0,finished=final,finish_reasons=['length' if final else None])]))
    queries.append(dict(any_preempted_request=False,requests=[dict(request_id=rid,computed_tokens_before_step=4096+i if role=='consumer' else 0,scheduled_input_queries=1 if role=='consumer' else 4096,original_prompt_tokens=4097 if role=='consumer' else 4096,prompt_input_queries=int(i==0) if role=='consumer' else 4096,post_prompt_input_queries=int(i>0) if role=='consumer' else 0)]))
   submit=t+50 if role=='consumer' else t+10
   calibration=dict(protocol='native_eager_B1C4096_host_step_calibration_v1',actual_loaded_timing_adaptor_sha256=files['scripts/worker_host_clock.py'],status='exact_outputs_and_logical_queries_passed_external_gates_pending',role=role,request_id=rid,warmup=warm,observed_engine_settings=settings,prompt_tokens=4096,canonical_generated_tokens=64,expected_role_outputs=count,output_ids=expected[1:] if role=='consumer' else expected[:1],observer_present=warm,active_call=None,engine_request_preemptions=0,clean_timing_qualified=False,serving_qualified=False,decoder_GPU_event_ms=None,end_to_end_goodput=None,primary_J_per_token=None,steps=steps,submit_unix_ns=submit,final_call_return_unix_ns=steps[-1]['end_unix_ns'],submit_to_final_call_return_host_ns=steps[-1]['end_unix_ns']-submit,post_prompt_decode_call_host_ms=[.00001]*62 if role=='consumer' else [],first_handoff_call_host_ms=.00001 if role=='consumer' else None,producer_first_observation=dict(request_id=rid,first_token=expected[0],producer_step_return_unix_ns=t+30,pair_sha256=run['pair_sha256'],document_index=document) if role=='consumer' else None)
   row=dict(trial=trial,document_index=document,warmup=warm,request_id=rid,status='exact_output_and_query_checks_passed',calibration=calibration,completed_unix_ns=t+1400,hardware_before=hardware.copy(),hardware_after=hardware.copy(),raw_energy_counter=dict(before=dict(query_start_unix_ns=t+1,query_end_unix_ns=t+2,status='available',energy_mj=t,error=None),after=dict(query_start_unix_ns=t+1401,query_end_unix_ns=t+1402,status='available',energy_mj=t+1,error=None)))
   if role=='producer':row.update(first_publication_return_unix_ns=t+35,all_native_sends_observed_unix_ns=t+40,consumer_completion_unix_ns=t+1310)
   if warm:calibration['warmup_observer_closed']=True;row['warmup_scheduler_rows']=queries
   run['trials'].append(row)
 if role!='stock':
  run['native_buffers']=dict(receive_store_entries=0,allocated_host_tensor_blocks=0)
  run['effective_native_transport']=proof['effective_native_transport'][role]
 if role=='consumer' and arm!='stock':
  grant=132 if arm=='green132' else 112
  run['green_control']=dict(requested_sm_count=grant,allocation=dict(actual_sm_count=grant,device_sm_count=132,green_context_id=2),initial_stream=dict(actual_sm_count=grant,green_context_id=2),wrapper_removed=True,total_calls=len(run['trials'])*63,actual_kernel_placement_qualified=False,clean_timing_qualified=False)
 return run,pair,proof

class Reader(unittest.TestCase):
 def check(self,run,pair,proof):return m.trial_metrics(run,pair,proof,request_id,validate_queries,{'CPU_fixture':'source'})
 def test_all_roles_modes_and_green_controls_keep_documents_separate(self):
  for role in ('stock','producer','consumer'):
   for mode in ('pilot','comparison'):
    for arm in ('stock','green132','green112'):
     run,pair,proof=fixture(role,mode,arm);metrics=self.check(run,pair,proof)
     self.assertEqual(set(metrics['by_document']),{'0','1'})
     for value in metrics['by_document'].values():
      self.assertEqual(len(value['whole_request_host_ms']),3 if mode=='pilot' else 10)
      self.assertTrue(all(len(v)==(62 if role=='consumer' else 0) for v in value['post_prompt_decode_calls_host_ms']))
     self.assertFalse(metrics['clean_timing_qualified']);self.assertIsNone(metrics['primary_J_per_token'])
 def test_wrong_exact_output_cache_phase_query_and_finish_rejected(self):
  changes=[lambda r:r['trials'][6]['calibration']['steps'][0]['returned_requests'][0].update(output_ids=[[999]]),lambda r:r['trials'][6]['calibration']['steps'][0]['returned_requests'][0].update(num_cached_tokens=0),lambda r:r['trials'][6]['calibration']['steps'][0].update(logical_input_queries=4096),lambda r:r['trials'][6]['calibration']['steps'][0].update(phase='post_prompt_decode'),lambda r:r['trials'][6]['calibration']['steps'][-1]['returned_requests'][0].update(finish_reasons=['stop']),lambda r:r['trials'][6]['calibration'].update(output_ids=[999]*63)]
  for change in changes:
   run,pair,proof=fixture();change(run)
   with self.assertRaises(AssertionError):self.check(run,pair,proof)
 def test_partial_rows_unclosed_warmups_and_timed_observers_rejected(self):
  changes=[lambda r:r['trials'].pop(),lambda r:r['trials'][0]['calibration'].update(warmup_observer_closed=False),lambda r:r['trials'][6]['calibration'].update(observer_present=True),lambda r:r['trials'][6].update(warmup_scheduler_rows=[]),lambda r:r.update(status='partial_or_failed'),lambda r:r['trials'][6]['calibration'].update(active_call={'CPU_fixture':True})]
  for change in changes:
   run,pair,proof=fixture();change(run)
   with self.assertRaises(AssertionError):self.check(run,pair,proof)
 def test_source_settings_hardware_grant_or_document_mismatch_rejected(self):
  changes=[lambda r:r.update(actual_loaded_actor_sha256='changed'),lambda r:r['trials'][6]['calibration'].update(actual_loaded_timing_adaptor_sha256='changed'),lambda r:r['trials'][6].update(document_index=1),lambda r:r['trials'][6]['hardware_after'].update(power_limit_w=500),lambda r:r['green_control']['allocation'].update(actual_sm_count=80),lambda r:r['green_control']['initial_stream'].update(green_context_id=3)]
  for change in changes:
   run,pair,proof=fixture(arm='green112');change(run)
   with self.assertRaises(AssertionError):self.check(run,pair,proof)
 def test_nonpositive_or_boolean_durations_and_nonmonotonic_intervals_rejected(self):
  for value in (0,-1,True,float('nan'),float('inf')):
   run,pair,proof=fixture();run['trials'][6]['calibration']['steps'][0]['host_elapsed_ns']=value
   with self.assertRaises(AssertionError):self.check(run,pair,proof)
  run,pair,proof=fixture();run['trials'][6]['calibration']['steps'][1]['start_unix_ns']=1
  with self.assertRaises(AssertionError):self.check(run,pair,proof)
 def test_counter_after_completed_stamp_is_valid_lifecycle_not_decoder_energy(self):
  run,pair,proof=fixture();metrics=self.check(run,pair,proof)
  raw=metrics['by_document']['0']['raw_energy'][0]
  self.assertEqual(raw['raw_counter_delta_mj'],1);self.assertIsNone(raw['primary_J_per_token'])
  run['trials'][0]['raw_energy_counter']['after']['energy_mj']=0
  raw=self.check(run,pair,proof)['by_document']['0']['raw_energy'][0];self.assertEqual(raw['status'],'counter_reset')
 def test_counter_query_overlap_or_after_cleanup_rejected(self):
  for key,value in [('query_start_unix_ns',1),('query_end_unix_ns',2000000000)]:
   run,pair,proof=fixture();run['trials'][0]['raw_energy_counter']['after'][key]=value
   with self.assertRaises(AssertionError):self.check(run,pair,proof)
 def test_paired_first_token_and_completion_match_actual_roles(self):
  producer,pair,proof=fixture('producer');consumer,_,_=fixture('consumer');m.paired(producer,consumer)
  producer['trials'][0]['first_publication_return_unix_ns']=consumer['trials'][0]['calibration']['submit_unix_ns']+1
  m.paired(producer,consumer) # Post-publication stamp is not a happens-before edge.
  consumer['trials'][0]['calibration']['producer_first_observation']['first_token']+=1
  with self.assertRaises(AssertionError):m.paired(producer,consumer)
 def test_runtime_budget_counts_twenty_future_timed_requests_and_no_pilot_samples(self):
  run,_,_=fixture();budget=m.runtime_bound(150,run)
  self.assertEqual(budget['future_timed_requests'],20);self.assertEqual(budget['future_warmup_requests'],6)
  self.assertEqual(budget['pilot_samples_in_performance_estimator'],0);self.assertLessEqual(budget['timeout_s'],900)
  for bad in (float('inf'),float('nan'),True,-1):
   with self.assertRaises(AssertionError):m.runtime_bound(bad,run)
  run['mode']='comparison'
  with self.assertRaises(AssertionError):m.runtime_bound(150,run)
 def test_inputs_detect_mutation_and_snapshot_digest_mismatch(self):
  with tempfile.TemporaryDirectory(dir=HERE/'results') as directory:
   root=Path(directory);p=root/'input';p.write_text('CPU fixture');inputs=m.Inputs();inputs.checked(p)
   p.write_text('changed')
   with self.assertRaises(AssertionError):inputs.unchanged()
   with self.assertRaises(AssertionError):inputs.checked(p)
 def test_pinned_clock_function_rejects_drift_and_nonfinite_endpoint(self):
  run,pair,proof=fixture();metrics=self.check(run,pair,proof)
  with tempfile.TemporaryDirectory(dir=HERE/'results') as directory:
   monitor=Path(directory)/'monitor.jsonl';monitor.write_text(json.dumps(dict(unix_ns=1,sm_clock_mhz=1980,memory_clock_mhz=1593))+'\n')
   path=REPO/'scripts/shoreline_campaign.py';windows=metrics['clock_windows']
   self.assertTrue(m.pinned_clock(path,windows,monitor)['passed'])
   windows[0]['hardware_after']['sm_clock_mhz']=1200
   self.assertFalse(m.pinned_clock(path,windows,monitor)['passed'])
   windows[0]['hardware_after']['sm_clock_mhz']=float('nan')
   with self.assertRaises(AssertionError):m.pinned_clock(path,windows,monitor)
 def test_no_GPU_library_imported(self):self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
