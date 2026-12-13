"""CPU layout fixture; functional/process provenance deliberately mocked.

Real shared trial/query/pair/clock/hash/statistical code executes on synthetic
26request records. No fake artifact is retained as a GPU measurement.
"""
from pathlib import Path
from types import SimpleNamespace as S
import hashlib,importlib.util,json,sys,tempfile,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent;REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE.parent/'clean_reader_preparation_17073275'))
from test_reader import fixture,request_id,validate_queries,m as shared
s=importlib.util.spec_from_file_location('full_quant_reader_CPU',HERE/'candidate/h200_review_eager_worker_quant.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)

def write(p,value):Path(p).write_text(json.dumps(value))
def shift(value,offset):
 if isinstance(value,dict):return {k:(v+offset if k.endswith('_unix_ns') and type(v) is int else shift(v,offset)) for k,v in value.items()}
 if isinstance(value,list):return [shift(v,offset) for v in value]
 return value
class FullReader(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def build(self):
  for folder in ('results','environment'):(self.root/folder).mkdir()
  controller=HERE/'candidate/h200_eager_worker_host_quant.py';(self.root/'environment/controller_source.py').write_bytes(controller.read_bytes())
  sources={q.SHARED:Path(shared.__file__).read_bytes(),'shoreline_statistics.py':(REPO/'scripts/shoreline_statistics.py').read_bytes(),'shoreline_campaign.py':(REPO/'scripts/shoreline_campaign.py').read_bytes(),'h200_producer_timing_role.py':(REPO/'scripts/h200_producer_timing_role.py').read_bytes(),'h200_review_eager_worker_quant.py':q.SOURCE_AT_IMPORT,q.CONTROLLER:controller.read_bytes()}
  files={'scripts/'+n:hashlib.sha256(v).hexdigest() for n,v in sources.items()}
  files.update({'scripts/h200_eager_worker_host_role.py':'CPU_actor_SHA','scripts/worker_host_clock.py':'CPU_clock_SHA'})
  captures=[];cases=[];proof_shas={};self.runs={}
  accounting=shared.literal(REPO/'scripts/h200_producer_timing_role.py','ACCOUNTING_SOURCES')
  for a in range(3):
   for i,(label,arm,condition) in enumerate(q.phases('decoder_full_vs_restricted')):
    phase=self.root/f'a{a}'/f'p{i}_{label}_{arm}';stage=phase/condition;stage.mkdir(parents=True)
    records=[]
    for role in ('producer','consumer'):
     base=stage/role
     for folder in ('runs/timing','results/processes','results/monitors','environment/source_snapshots'):(base/folder).mkdir(parents=True)
     run,pair,proof=fixture(role,mode='comparison',arm=arm);offset=(3*a+i)*2000000000
     run=shift(run,offset);run['acquisition']=a;pair.update(acquisition=a,hostname='CPU_host',deadline_unix_s=offset/1e9+10.)
     proof['numerical_files']=files
     proof_path=self.root/('proof_'+arm+'.json');write(proof_path,proof);proof_shas[arm]=q.sha(proof_path)
     pair.update(functional_proof=str(proof_path),functional_proof_sha256=q.sha(proof_path));pair_path=stage/'pair.json';write(pair_path,pair)
     run.update(pair_sha256=q.sha(pair_path),functional_proof_sha256=q.sha(proof_path),request_accounting_source_sha256=accounting)
     for row in run['trials']:
      if role=='consumer':row['calibration']['producer_first_observation']['pair_sha256']=run['pair_sha256']
     run_path=base/'runs/timing/run.json';write(run_path,run)
     ready_path=base/'results/CPU_ready.json';write(ready_path,dict(actor_pid=1000+len(self.runs),actor_start_ticks=10000+len(self.runs)))
     proc_path=base/'results/processes/matched_eager_worker_host.json';write(proc_path,dict(monitor=dict(completion_boundary=dict(ready=str(ready_path)))))
     monitor=base/'results/monitors/matched_eager_worker_host.jsonl';monitor.write_text(json.dumps(dict(unix_ns=1,sm_clock_mhz=1980,memory_clock_mhz=1593))+'\n')
     write(base/'session.json',dict(allocated_GPU_UUIDs=['GPU_CPU_producer','GPU_CPU_consumer']))
     for name,data in sources.items():(base/'environment/source_snapshots'/(files['scripts/'+name]+'.py')).write_bytes(data)
     records.append(dict(role=role,base=str(base),run=str(run_path),run_sha256=q.sha(run_path),process=str(proc_path),process_sha256=q.sha(proc_path),monitor=str(monitor),monitor_sha256=q.sha(monitor)))
     self.runs[str(base)]=(run_path,proc_path,monitor)
    captures.append(dict(acquisition=a,label=label,arm=arm,condition=condition,phase=str(phase),records=records))
    cases.append(dict(acquisition=a,phase_index=i,label=label,arm=arm,condition=condition,status='closed_lifecycles_pending_independent_review'))
  self.outcome=dict(mode='comparison',question='decoder_full_vs_restricted',pilot_samples_in_performance_estimator=0,status='fixed3x10_captured_pending_independent_review',captures=captures)
  write(self.root/'results/worker_outcome.json',self.outcome);write(self.root/'case_manifest.json',dict(mode='comparison',cases=cases))
  write(self.root/'environment/admission.json',dict(pilot_samples_in_performance_estimator=0,source=dict(numerical_files=files,numerical_identity='CPU_source'),proof_sha256=proof_shas,allocation=dict(job_id='CPU_job',hostname='CPU_host',effective_launch_cutoff_unix_s=100)))
 def read(self):
  original=q.module
  def choose(path):return shared if q.sha(path)==hashlib.sha256(shared.SOURCE_AT_IMPORT).hexdigest() else original(path)
  def process(base,*args):
   run,proc,monitor=self.runs[str(base)];return q.load(run),q.load(proc),monitor
  with patch.object(q,'module',side_effect=choose),patch.object(shared,'functional_inputs',return_value=(request_id,validate_queries)),patch.object(shared,'process_review',side_effect=process):return q.review(self.root,draws=100)
 def test_full_decoder_layout_replays_all26request_rows_per_arm_and_stays_unadmitted(self):
  self.build();result=self.read()
  self.assertTrue(result['source_clock_trial_structure_passed'],result['errors']);self.assertEqual(len(result['rows']),18)
  self.assertAlmostEqual(result['by_document']['0']['unadmitted_ratio']['value'],1.)
  self.assertFalse(result['performance_qualified']);self.assertFalse(result['actual_decoder_kernel_restriction_qualified']);self.assertIsNone(result['end_to_end_goodput']);self.assertTrue(result['inputs_unchanged'])
 def test_parent_success_with_missing_last_phase_does_not_make_comparison_complete(self):
  self.build();self.outcome['captures'].pop();write(self.root/'results/worker_outcome.json',self.outcome)
  result=self.read();self.assertFalse(result['complete']);self.assertFalse(result['source_clock_trial_structure_passed']);self.assertTrue(result['errors'])
if __name__=='__main__':unittest.main(verbosity=2)
