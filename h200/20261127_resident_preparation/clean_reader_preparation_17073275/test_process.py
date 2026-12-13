"""Real CPU completion handshake plus synthetic retained process manifests.

Fake ancestry/UUIDs/commands below are test artifacts, never GPU provenance.
"""
from pathlib import Path
import copy,hashlib,importlib.util,json,os,socket,subprocess,sys,tempfile,time,unittest
from test_reader import fixture,m,HERE
BASE=HERE.parent
s=importlib.util.spec_from_file_location('CPU_completion',BASE/'native_clean_lifecycle_preparation_17073275/candidate/h200_actor_completion.py')
b=importlib.util.module_from_spec(s);s.loader.exec_module(b)

def write(path,value):Path(path).write_text(json.dumps(value))
class Process(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name);self.base=self.root/'consumer'
  for name in ('results/processes','results/monitors','results/idle_checks','environment/source_snapshots','logs','runs'):(self.base/name).mkdir(parents=True)
  self.run,self.pair,self.proof=fixture();self.pair['hostname']=socket.gethostname();self.pair_path=self.root/'pair.json';write(self.pair_path,self.pair)
  sources={'h200_session.py':b'CPU fixture supervisor, not executed\n','h200_eager_worker_host_role.py':b'CPU fixture actor manifest, not executed\n','h200_review_eager_worker_host.py':m.SOURCE_AT_IMPORT,'h200_actor_completion.py':Path(b.__file__).read_bytes()}
  files={}
  for name,data in sources.items():
   digest=hashlib.sha256(data).hexdigest();files['scripts/'+name]=digest
   (self.base/'environment/source_snapshots'/(digest+'.py')).write_bytes(data)
  identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
  self.proof.update(numerical_files=files,numerical_identity=identity)
  self.session=dict(slurm_job_id='CPU_job',gpu_uuid=self.run['gpu_uuid'],expected_hostname=socket.gethostname(),frozen_source_identity=identity,frozen_source_root=str(self.root/'deleted_node_local_source'),workspace=str(self.root/'deleted_node_workspace'),python=sys.executable,monitor_spool_protocol='node_local_jsonl_v1')
  self.run.update(source_identity=identity,actor_pid=os.getpid())
  self.output=self.base/'runs/timing'
  spec_path,self.spec=b.create(self.base,m.LABEL,self.session,self.output,time.time()+20,kind='native_eager_host_timing_v1')
  self.output.mkdir();write(self.output/'run.json',self.run);write(self.output/'cleanup.json',dict(status='complete',errors=[],distributed_initialized_after=False))
  code="""import importlib.util,json,os,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('completion',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=Path(sys.argv[2]);r=json.loads((p/'run.json').read_text());r['actor_pid']=os.getpid();(p/'run.json').write_text(json.dumps(r))
m.host_timing_complete(p,lambda:None)
"""
  child=subprocess.Popen([sys.executable,'-B','-c',code,b.__file__,str(self.output)],env=dict(os.environ,**{b.VARIABLE:str(spec_path)}),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  try:
   deadline=time.monotonic()+5
   while not Path(self.spec['ready']).exists():
    if child.poll() is not None:self.fail('CPU fixture exited: '+str(child.communicate()))
    self.assertLess(time.monotonic(),deadline);time.sleep(.005)
   ready=b.load(self.spec['ready'])
   self.sample=dict(unix_ns=time.time_ns(),gpu_uuid=self.session['gpu_uuid'],pids=[child.pid],owned_ancestry={str(child.pid):True})
   checked=b.inspect_ready(self.spec,self.sample,lambda pid:pid==child.pid and child.poll() is None,{child.pid})
   boundary=b.acknowledge(spec_path,self.spec,checked,self.sample)
   self.sample.update(completion_actor_pid=child.pid,completion_actor_owned=True,completion_actor_start_ticks=ready['actor_start_ticks'],completion_ready_sha256=boundary['ready_sha256'])
   out,err=child.communicate(timeout=5);self.assertEqual(child.returncode,0,(out,err))
  finally:
   if child.poll() is None:child.kill()
   child.communicate(timeout=5)
  self.monitor=self.base/'results/monitors'/(m.LABEL+'.jsonl');self.monitor.write_text(json.dumps(self.sample)+'\n')
  self.log=self.base/'logs'/(m.LABEL+'.log');self.log.write_text('CPU fixture only\n')
  self.process=dict(status='complete',exit_code=0,label=m.LABEL,pid=child.pid,source_freeze_identity=identity,script_sha256={Path(n).name:h for n,h in files.items()},actual_loaded_supervisor_source_sha256=files['scripts/h200_session.py'],command=[sys.executable,str(Path(self.session['frozen_source_root'])/'scripts'/m.ENTRY),'--pair-config',str(self.pair_path),'--role','consumer','--gpu-uuid',self.session['gpu_uuid'],'--output',str(self.output)],log_sha256=m.sha(self.log),allocation_verification=dict(job_id='CPU_job',state='RUNNING',hostname=socket.gethostname()),actor_completion_required=True,actor_completion_kind='native_eager_host_timing_v1',actor_completion_spec=str(spec_path),monitor=dict(failure=None,source=str(self.monitor),completion_boundary=boundary,publication=dict(protocol='node_local_jsonl_v1',local_source=str(Path(self.session['workspace'])/'monitor_spool/CPU_fixture'),status='closed_writer_bytes_verified',writer_stopped_before_copy=True,bytes=self.monitor.stat().st_size,sha256=m.sha(self.monitor))))
  self.process_path=self.base/'results/processes'/(m.LABEL+'.json');write(self.process_path,self.process)
  write(self.base/'results/idle_checks'/(m.LABEL+'.json'),dict(passed=True,required_idle_s=10));write(self.base/'results/current_process.json',dict(status='idle'))
 def tearDown(self):self.tmp.cleanup()
 def review(self):return m.process_review(self.base,self.session,self.pair_path,self.proof,'consumer',m.Inputs())
 def test_closed_process_uses_retained_snapshots_after_node_source_is_gone(self):
  self.assertFalse(Path(self.session['frozen_source_root']).exists());self.assertFalse(Path(self.session['workspace']).exists())
  run,process,monitor=self.review();self.assertEqual(run['actor_pid'],process['pid']);self.assertEqual(monitor,self.monitor)
 def test_wrong_command_or_missing_positive_completion_rejected(self):
  original=copy.deepcopy(self.process)
  self.process['command'][self.process['command'].index('--role')+1]='producer';write(self.process_path,self.process)
  with self.assertRaises(AssertionError):self.review()
  self.process=original;self.process['actor_completion_required']=False;write(self.process_path,self.process)
  with self.assertRaises(AssertionError):self.review()
 def test_snapshot_log_or_monitor_mutation_rejected(self):
  for path in (self.log,self.monitor,self.base/'environment/source_snapshots'/(self.proof['numerical_files']['scripts/h200_session.py']+'.py')):
   original=path.read_bytes();path.write_bytes(original+b'changed')
   with self.assertRaises(AssertionError):self.review()
   path.write_bytes(original)
 def test_foreign_ancestry_rejected_even_with_rehashed_monitor_publication(self):
  sample=copy.deepcopy(self.sample);sample['owned_ancestry'][str(self.process['pid'])]=False
  self.monitor.write_text(json.dumps(sample)+'\n')
  publication=self.process['monitor']['publication'];publication.update(bytes=self.monitor.stat().st_size,sha256=m.sha(self.monitor));write(self.process_path,self.process)
  with self.assertRaises(AssertionError):self.review()
 def test_deadline_artifact_blocks_otherwise_complete_lifecycle(self):
  write(self.output/'deadline.json',dict(status='failed_deadline'))
  with self.assertRaises(AssertionError):self.review()
if __name__=='__main__':unittest.main(verbosity=2)
