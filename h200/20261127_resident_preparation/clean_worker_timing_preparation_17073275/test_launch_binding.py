from pathlib import Path
import copy,importlib.util,json,unittest
HERE=Path(__file__).resolve().parent
p=HERE/'candidate/closed_finite_proof.py';s=importlib.util.spec_from_file_location('prospective_closed_launch_proof',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Bindings(unittest.TestCase):
 def fixture(self):
  proof=json.loads((HERE/'results/historical_stock_launch_prerequisites_v2.json').read_text())
  uuids=proof['allocated_GPU_UUIDs'];reference=proof['references'][0]
  pair=dict(protocol='matched_eager_worker_host_timing_v1',synthetic_payload=False,job_id=proof['job_id'],hostname=proof['hostname'],consumer_control='stock',roles={r:dict(gpu_uuid=u) for r,u in zip(('producer','consumer'),uuids)},context=4096,generated_tokens=64,mode='pilot',warmup_trials=3,timed_trials=3,acquisition=0,document_index=0,reference_run=reference['source'],reference_run_sha256=reference['source_sha256'],strict_HF_reference=reference['HF_reference'],strict_HF_reference_sha256=reference['HF_reference_sha256'],deadline_unix_s=150.)
  session=dict(slurm_job_id=proof['job_id'],expected_hostname=proof['hostname'],frozen_source_identity=proof['numerical_identity'],allocated_GPU_UUIDs=uuids,gpu_uuid=uuids[1])
  allocation=dict(job_id=proof['job_id'],hostname=proof['hostname'],state='RUNNING',effective_launch_cutoff_unix_s=200.,scheduler_end_unix_s=220.)
  return proof,pair,session,allocation
 def invoke(self,f,role='consumer'):return m.bind_for_actor(f[0],f[1],f[2],role,f[3],100.)
 def test_actual_archived_functional_inputs_bind_without_granting_timing(self):
  f=self.fixture();r=self.invoke(f);self.assertEqual(len(r['request']['expected_output_ids']),64);self.assertFalse(r['live_scheduler_query_performed']);self.assertFalse(r['clean_timing_qualified']);self.assertFalse(r['serving_qualified'])
 def test_a_different_allocation_cannot_reuse_old_certificate(self):
  f=self.fixture();f[3]['job_id']='other'
  with self.assertRaises(AssertionError):self.invoke(f)
 def test_pending_allocation_cannot_enter_actor(self):
  f=self.fixture();f[3]['state']='PENDING'
  with self.assertRaises(AssertionError):self.invoke(f)
 def test_different_source_or_GPU_pair_is_rejected(self):
  for key,value in [('frozen_source_identity','other'),('allocated_GPU_UUIDs',['GPU-other1','GPU-other2']),('gpu_uuid','GPU-other')]:
   f=self.fixture();f[2][key]=value
   with self.assertRaises(AssertionError):self.invoke(f)
 def test_wrong_worker_control_cannot_reuse_full_worker_proof(self):
  f=self.fixture();f[1]['consumer_control']='green112'
  with self.assertRaises(AssertionError):self.invoke(f)
 def test_document_reference_identity_is_bound(self):
  for key,value in [('document_index',True),('reference_run_sha256','other'),('strict_HF_reference_sha256','other')]:
   f=self.fixture();f[1][key]=value
   with self.assertRaises(AssertionError):self.invoke(f)
 def test_trial_protocol_and_deadline_are_not_relaxed(self):
  for key,value in [('warmup_trials',2),('timed_trials',2),('acquisition',True),('deadline_unix_s',300.),('deadline_unix_s',float('nan'))]:
   f=self.fixture();f[1][key]=value
   with self.assertRaises(AssertionError):self.invoke(f)
 def test_bad_dependency_hash_rejected_without_modifying_original(self):
  f=self.fixture();path=next(iter(f[0]['dependency_sha256']));f[0]['dependency_sha256'][path]='bad'
  with self.assertRaises(AssertionError):self.invoke(f)
 def test_stock_targets_producer_UUID(self):
  f=self.fixture();f[2]['gpu_uuid']=f[0]['allocated_GPU_UUIDs'][0]
  self.assertEqual(self.invoke(f,role='stock')['role'],'stock')
 def test_changed_validator_source_is_not_accepted(self):
  f=self.fixture();f[0]['validator_sha256']='other'
  with self.assertRaisesRegex(AssertionError,'validator source differs'):self.invoke(f)
 def test_launch_proof_cannot_launder_qualification(self):
  f=self.fixture();f[0]['clean_timing_qualified']=True
  with self.assertRaises(AssertionError):self.invoke(f)
if __name__=='__main__':unittest.main(verbosity=2)
