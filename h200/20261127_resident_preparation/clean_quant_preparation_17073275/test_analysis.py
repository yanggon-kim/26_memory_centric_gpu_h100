"""Synthetic CPU statistics fixtures, never measurement evidence."""
from pathlib import Path
import copy,hashlib,importlib.util,sys,unittest
HERE=Path(__file__).resolve().parent;REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module(HERE/'candidate/h200_review_eager_worker_quant.py','quant_analysis_CPU')
stats=module(REPO/'scripts/shoreline_statistics.py','pinned_statistics_CPU')

def rows(question):
 result=[]
 for acquisition in range(3):
  for i,(label,arm,condition) in enumerate(m.phases(question)):
   for role in (('producer','consumer') if condition=='native' else ('stock',)):
    candidate=label in ('restricted','native')
    primary=1.03 if candidate else 1.
    metrics={'by_document':{}}
    for document in ('0','1'):
     scale=1. if document=='0' else 2.
     metrics['by_document'][document]=dict(post_prompt_decode_calls_host_ms=[[primary*scale]*62 for _ in range(10)] if role=='consumer' else [[]]*10,prefill_first_call_host_ms=[primary*scale]*10 if role!='consumer' else [])
    clock=dict(passed=True,clocks={k:dict(minimum=v,maximum=v,max_min_ratio=1.) for k,v in [('sm_clock_mhz',1980),('memory_clock_mhz',1593)]})
    result.append(dict(acquisition=acquisition,label=label,arm=arm,condition=condition,role=role,gpu_uuid='GPU_CPU_'+('consumer' if role=='consumer' else 'producer'),source_identity='CPU_source',reference_signature='CPU_ref',process_identity=[1000+len(result),12345+len(result)],phase_start_unix_ns=(3*acquisition+i)*1000000+1,phase_end_unix_ns=(3*acquisition+i)*1000000+500000,hardware_signature=dict(sm_count=132,l2_bytes=60*1024**2,power_limit_w=700),metrics=metrics,clock=clock))
 return result
class Statistics(unittest.TestCase):
 def analyze(self,values,question='decoder_full_vs_restricted',errors=None):return m.analyze(values,errors or [],question,stats,draws=100)
 def test_exact_constant_ratio_uses_three_acquisitions_and_keeps_documents_separate(self):
  result=self.analyze(rows('decoder_full_vs_restricted'))
  self.assertTrue(result['source_clock_trial_structure_passed'])
  for document in ('0','1'):
   value=result['by_document'][document];ratio=value['unadmitted_ratio']
   self.assertAlmostEqual(ratio['value'],1.03);self.assertAlmostEqual(ratio['ci95'][0],1.03);self.assertAlmostEqual(ratio['ci95'][1],1.03)
   self.assertEqual(len(value['raw_primary_request_values_ms']['restricted']),3)
   self.assertTrue(all(len(v)==10 for v in value['raw_primary_request_values_ms']['restricted']))
  self.assertAlmostEqual(result['by_document']['1']['unadmitted_reference_ms']['value'],2.)
  self.assertFalse(result['performance_qualified']);self.assertFalse(result['clean_timing_qualified']);self.assertFalse(result['actual_decoder_kernel_restriction_qualified']);self.assertFalse(result['serving_qualified']);self.assertIsNone(result['end_to_end_goodput']);self.assertEqual(result['pilot_samples_in_estimator'],0)
 def test_producer_ratio_uses_single_prefill_call_not_consumer_time(self):
  values=rows('producer_connector_penalty');result=self.analyze(values,'producer_connector_penalty')
  self.assertTrue(result['source_clock_trial_structure_passed']);self.assertAlmostEqual(result['by_document']['0']['unadmitted_ratio']['value'],1.03)
 def test_missing_duplicate_or_partial_cohort_has_no_ratio(self):
  original=rows('decoder_full_vs_restricted')
  for values in (original[:-1],original+[copy.deepcopy(original[0])],original[6:]):
   result=self.analyze(values);self.assertFalse(result['source_clock_trial_structure_passed']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_reusing_one_process_for_two_phases_is_rejected(self):
  values=rows('decoder_full_vs_restricted');values[1]['process_identity']=values[0]['process_identity']
  result=self.analyze(values);self.assertFalse(result['independent_process_gate']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_overlapping_same_GPU_phase_windows_are_rejected(self):
  values=rows('decoder_full_vs_restricted');values[2]['phase_start_unix_ns']=1
  result=self.analyze(values);self.assertFalse(result['nonoverlapping_role_windows_gate']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_pooled_clock_drift_rejected_even_when_each_arm_is_stable(self):
  values=rows('decoder_full_vs_restricted')
  for row in values:
   if row['label']=='restricted':row['clock']['clocks']['sm_clock_mhz'].update(minimum=1800,maximum=1800)
  result=self.analyze(values);self.assertFalse(result['clock_gate']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_within_and_across_acquisition_full_reference_drift_rejected(self):
  for whole in (False,True):
   values=rows('decoder_full_vs_restricted')
   for row in values:
    if row['role']=='consumer' and (row['label']=='full_after' if not whole else row['acquisition']==2 and row['label']!='restricted'):
     row['metrics']['by_document']['0']['post_prompt_decode_calls_host_ms']=[[1.1]*62 for _ in range(10)]
   result=self.analyze(values);self.assertFalse(result['drift_gate']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_wrong_document_trial_or_step_count_rejected(self):
  for mode in ('trials','steps'):
   values=rows('decoder_full_vs_restricted');row=next(r for r in values if r['role']=='consumer')
   calls=row['metrics']['by_document']['0']['post_prompt_decode_calls_host_ms']
   if mode=='trials':calls.pop()
   else:calls[0].pop()
   result=self.analyze(values);self.assertFalse(result['counts_gate']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_changed_source_reference_hardware_or_physical_pair_rejected(self):
  for field,value in [('source_identity','changed'),('reference_signature','changed'),('hardware_signature',{'sm_count':80}),('gpu_uuid','GPU_CPU_other')]:
   values=rows('decoder_full_vs_restricted');values[0][field]=value
   result=self.analyze(values);self.assertFalse(result['source_clock_trial_structure_passed']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_explicit_reader_error_blocks_statistics(self):
  result=self.analyze(rows('decoder_full_vs_restricted'),errors=[{'CPU_fixture':'bad payload'}]);self.assertFalse(result['complete']);self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])
 def test_empty_data_and_no_GPU_import(self):
  result=self.analyze([]);self.assertFalse(result['source_clock_trial_structure_passed']);self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
