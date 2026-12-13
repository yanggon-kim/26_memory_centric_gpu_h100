"""Whole-reader CPU layout fixtures with explicitly mocked provenance.

Trial metrics, pairing, hashes, clock function, coverage and budget run normally.
Functional provenance and process supervision are mocked; these are not GPU data.
"""
from pathlib import Path
import copy,json,tempfile,unittest
from unittest.mock import patch
from test_reader import fixture,m,HERE,REPO,request_id,validate_queries

def write(path,value):Path(path).write_text(json.dumps(value))
class Campaign(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def build(self,question):
  for name in ('results','environment'):(self.root/name).mkdir()
  plans=m.expected_phases(question);captures=[];cases=[];self.runs={};proof_digests={}
  controller=self.root/'environment/controller_source.py';controller.write_text('CPU fixture controller only\n');controller_sha=m.sha(controller)
  accounting=m.literal(REPO/'scripts/h200_producer_timing_role.py','ACCOUNTING_SOURCES')
  for index,(arm,condition) in enumerate(plans):
   phase=self.root/f'p{index}_{condition}_{arm}';stage=phase/condition;stage.mkdir(parents=True)
   roles=('producer','consumer') if condition=='native' else ('stock',)
   records=[]
   for role in roles:
    base=stage/role;base.mkdir()
    run,pair,proof=fixture(role,arm=arm)
    proof['numerical_files']['scripts/h200_eager_worker_host_campaign.py']=controller_sha
    proof_path=self.root/('proof_'+arm+'.json');write(proof_path,proof);proof_digests[arm]=m.sha(proof_path)
    pair.update(hostname='CPU_host',functional_proof=str(proof_path),functional_proof_sha256=m.sha(proof_path));pair_path=stage/'pair.json';write(pair_path,pair)
    run['pair_sha256']=m.sha(pair_path);run['functional_proof_sha256']=m.sha(proof_path)
    for row in run['trials']:
     if role=='consumer':row['calibration']['producer_first_observation']['pair_sha256']=run['pair_sha256']
    run['request_accounting_source_sha256']=accounting
    for folder in ('runs/timing','results/processes','results/monitors'):(base/folder).mkdir(parents=True)
    run_path=base/'runs/timing/run.json';write(run_path,run)
    process_path=base/'results/processes'/(m.LABEL+'.json');write(process_path,dict(elapsed_s=150))
    monitor=base/'results/monitors'/(m.LABEL+'.jsonl');monitor.write_text(json.dumps(dict(unix_ns=1,sm_clock_mhz=1980,memory_clock_mhz=1593))+'\n')
    write(base/'session.json',dict(allocated_GPU_UUIDs=['GPU_CPU_producer','GPU_CPU_consumer']))
    record=dict(role=role,base=str(base),run=str(run_path),run_sha256=m.sha(run_path),process=str(process_path),process_sha256=m.sha(process_path),monitor=str(monitor),monitor_sha256=m.sha(monitor))
    records.append(record);self.runs[str(base)]=(run_path,process_path,monitor)
   captures.append(dict(arm=arm,condition=condition,phase=str(phase),records=records))
   cases.append(dict(index=index,arm=arm,condition=condition,status='closed_lifecycles_pending_independent_review'))
  first=next(iter(self.runs.values()))[0];first_arm=plans[0][0];proof=m.load(self.root/('proof_'+first_arm+'.json'))
  write(self.root/'environment/admission.json',dict(source=dict(numerical_files=proof['numerical_files'],numerical_identity='CPU_source',controller_sha256=controller_sha),proof_sha256=proof_digests,allocation=dict(job_id='CPU_job',hostname='CPU_host',effective_launch_cutoff_unix_s=20)))
  self.outcome=dict(question=question,mode='pilot',status='pilot_captured_pending_independent_review',captures=captures)
  write(self.root/'results/worker_outcome.json',self.outcome);write(self.root/'case_manifest.json',dict(mode='pilot',protocol=m.PROTOCOL,cases=cases))
 def read(self):
  def process(base,*args):
   run,process,monitor=self.runs[str(base)];return m.load(run),m.load(process),monitor
  def snapshot(base,name,files,inputs):return REPO/'scripts'/name
  with patch.object(m,'functional_inputs',return_value=(request_id,validate_queries)),patch.object(m,'process_review',side_effect=process),patch.object(m,'snapshot',side_effect=snapshot):return m.review(self.root)
 def test_both_pilot_questions_complete_but_never_qualify_performance(self):
  self.build('decoder_full_vs_restricted');result=self.read()
  self.assertTrue(result['capture_complete_and_correct']);self.assertEqual(len(result['rows']),4)
  self.assertTrue(result['clock_envelopes_passed']);self.assertFalse(result['performance_qualified']);self.assertFalse(result['clean_timing_qualified']);self.assertFalse(result['actual_decoder_kernel_restriction_qualified']);self.assertIsNone(result['end_to_end_goodput'])
  self.assertEqual(result['pilot_samples_in_performance_estimator'],0)
 def test_producer_controls_and_native_pair_complete_with_separate_documents(self):
  self.build('producer_connector_penalty');result=self.read();self.assertTrue(result['capture_complete_and_correct'])
  self.assertEqual({(r['condition'],r['role']) for r in result['rows']},{('stock_before','stock'),('native','producer'),('native','consumer'),('stock_after','stock')})
  self.assertTrue(all(set(r['metrics']['by_document'])=={'0','1'} for r in result['rows']))
 def test_missing_arm_parent_success_does_not_make_complete_pilot(self):
  self.build('decoder_full_vs_restricted');self.outcome['captures'].pop();write(self.root/'results/worker_outcome.json',self.outcome)
  result=self.read();self.assertFalse(result['capture_complete_and_correct']);self.assertTrue(result['errors'])
 def test_wrong_output_is_retained_as_rejection_despite_parent_success(self):
  self.build('decoder_full_vs_restricted');record=self.outcome['captures'][1]['records'][1]
  path=Path(record['run']);run=m.load(path);run['trials'][6]['calibration']['output_ids'][0]=999;write(path,run)
  record['run_sha256']=m.sha(path);write(self.root/'results/worker_outcome.json',self.outcome)
  result=self.read();self.assertFalse(result['capture_complete_and_correct']);self.assertTrue(result['errors']);self.assertFalse(result['performance_qualified'])
 def test_clock_drift_keeps_raw_runtime_budget_but_never_qualifies_timing(self):
  self.build('decoder_full_vs_restricted');record=self.outcome['captures'][0]['records'][1]
  path=Path(record['run']);run=m.load(path);run['trials'][6]['hardware_after']['sm_clock_mhz']=1200;write(path,run)
  record['run_sha256']=m.sha(path);write(self.root/'results/worker_outcome.json',self.outcome)
  result=self.read();self.assertTrue(result['capture_complete_and_correct']);self.assertFalse(result['clock_envelopes_passed']);self.assertFalse(result['clean_timing_qualified'])
  self.assertTrue(all(r['runtime_budget']['pilot_samples_in_performance_estimator']==0 for r in result['rows']))
if __name__=='__main__':unittest.main(verbosity=2)
