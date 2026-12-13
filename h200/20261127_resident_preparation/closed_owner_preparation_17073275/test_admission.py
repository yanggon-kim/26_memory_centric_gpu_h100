"""CPU archive/observation fixtures only; no model, Slurm or GPU execution."""
from pathlib import Path
import copy,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,unittest
HERE=Path(__file__).resolve().parent
p=HERE/'candidate/h200_closed_worker_admission.py';s=importlib.util.spec_from_file_location('closed_owner_CPU',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def write(p,value):Path(p).write_text(json.dumps(value))
def profiles(arm='green112'):
 result={}
 for role in ('producer','consumer'):
  semantic=dict(protocol=m.SEMANTIC,coverage=dict(all_expected_callbacks_observed=True),all_core_callbacks_have_launch_correlated_kernels=True,profiler_diagnostics=dict(blocking_diagnostics=[]),launch_unmatched_kernel_rowids=[999])
  result[role]=dict(semantic_launch_review=semantic,exported_record_closure=dict(passed=True),unresolved_API_kernel_records=[],outside_capture_launch_rowids=[],foreign_kernel_globalPids=[],correlated_kernel_count=100,captured_green_context_ids=[2] if role=='consumer' and arm!='stock' else [0],all_observed_capture_kernels_full_context=True)
  if role=='consumer' and arm!='stock':result[role]['worker_steps']=dict(status='structural_worker_step_context_agreement',all_observed_worker_step_launches_expected_context=True,requested_sm_count=132 if arm=='green132' else 112,granted_sm_count=132 if arm=='green132' else 112,expected_green_context_id=2)
 return result
class Admission(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=HERE/'results');self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def archive_fixture(self):
  root=self.root/'case';(root/'results').mkdir(parents=True)
  (root/'payload.bin').write_bytes(bytes(range(256)));write(root/'results/source.json',dict(classification='CPU fixture only'))
  manifest=root/'results/archive_content_manifest_CPU.json'
  rows=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=m.sha(p)) for p in sorted(root.rglob('*')) if p.is_file()]
  write(manifest,dict(files=rows));archive=self.root/'case.tar.gz'
  with tarfile.open(archive,'w:gz',dereference=True) as stream:
   for row in rows:stream.add(root/row['path'],arcname=root.name+'/'+row['path'])
   stream.add(manifest,arcname=root.name+'/'+str(manifest.relative_to(root)))
  receipt=root/'results/archive_transfer_CPU.json'
  write(receipt,dict(status='archive_transfer_verified',every_archive_member_verified=True,archive=str(archive),archive_sha256=m.sha(archive),source_manifest=str(manifest),manifest_sha256=m.sha(manifest)))
  return root,archive,manifest,receipt
 def test_strict_archive_members_and_current_tree_verified_without_writes(self):
  root,archive,manifest,receipt=self.archive_fixture();before={str(p):m.sha(p) for p in self.root.rglob('*') if p.is_file()}
  proof,inputs=m.sealed_parent(root)
  self.assertTrue(proof['every_member_verified']);self.assertTrue(proof['live_tree_matches_archive']);self.assertEqual(proof['members_verified'],3)
  self.assertEqual(len(inputs),4);self.assertEqual(before,{str(p):m.sha(p) for p in self.root.rglob('*') if p.is_file()})
 def test_live_tree_mutation_is_rejected_even_when_archive_and_receipt_are_valid(self):
  root,*_=self.archive_fixture();(root/'payload.bin').write_bytes(b'x'*256)
  with self.assertRaisesRegex(AssertionError,'live input tree differs'):m.sealed_parent(root)
 def test_new_untracked_metadata_in_sealed_parent_is_rejected(self):
  root,*_=self.archive_fixture();write(root/'results/observer_extra.json',dict(CPU_fixture=True))
  with self.assertRaisesRegex(AssertionError,'live input tree differs'):m.sealed_parent(root)
 def test_archive_corruption_rejected_despite_verified_status_flag(self):
  root,archive,*_=self.archive_fixture()
  with archive.open('ab') as stream:stream.write(b'changed')
  with self.assertRaises(AssertionError):m.sealed_parent(root)
 def test_archive_member_rewrite_with_updated_outer_sha_still_rejected(self):
  root,archive,manifest,receipt=self.archive_fixture();rows=json.loads(manifest.read_text())['files']
  with tarfile.open(archive,'w:gz') as stream:
   for row in rows:
    data=b'x'*row['bytes'];item=tarfile.TarInfo(root.name+'/'+row['path']);item.size=len(data);stream.addfile(item,io.BytesIO(data))
   stream.add(manifest,arcname=root.name+'/'+str(manifest.relative_to(root)))
  data=json.loads(receipt.read_text());data['archive_sha256']=m.sha(archive);write(receipt,data)
  with self.assertRaises(AssertionError):m.sealed_parent(root)
 def test_symlink_root_or_extra_symlink_is_rejected(self):
  root,*_=self.archive_fixture();link=self.root/'link';link.symlink_to(root,target_is_directory=True)
  with self.assertRaises(AssertionError):m.sealed_parent(link)
  (root/'link').symlink_to(root/'payload.bin')
  with self.assertRaises(AssertionError):m.sealed_parent(root)
 def test_complete_stock_green132_and_green112_observations_stay_provisional(self):
  for arm in ('stock','green132','green112'):
   result=m.evaluate(profiles(arm),arm);self.assertTrue(result['bounded_clean_capture_observations_ready']);self.assertFalse(result['actual_decoder_kernel_restriction_qualified']);self.assertFalse(result['clean_timing_qualified']);self.assertFalse(result['trace_completeness_qualified']);self.assertFalse(result['performance_qualified']);self.assertIsNone(result['primary_J_per_token']);self.assertFalse(result['live_allocation_verified_by_this_reader'])
 def test_v1_or_missing_outer_callback_is_rejected(self):
  for change in ('protocol','coverage','launches'):
   value=profiles();semantic=value['consumer']['semantic_launch_review']
   if change=='protocol':semantic['protocol']='native_finite_eager_module_NVTX_v1'
   elif change=='coverage':semantic['coverage']['all_expected_callbacks_observed']=False
   else:semantic['all_core_callbacks_have_launch_correlated_kernels']=False
   self.assertFalse(m.evaluate(value,'green112')['bounded_clean_capture_observations_ready'])
 def test_api_closure_profiler_diagnostic_or_empty_kernels_block(self):
  for change in ('closure','diagnostic','empty','bool_count'):
   value=profiles()
   if change=='closure':value['consumer']['exported_record_closure']['passed']=False
   elif change=='diagnostic':value['consumer']['semantic_launch_review']['profiler_diagnostics']['blocking_diagnostics']=[{'CPU_fixture':'drop'}]
   else:value['consumer']['correlated_kernel_count']=0 if change=='empty' else True
   self.assertFalse(m.evaluate(value,'green112')['bounded_clean_capture_observations_ready'])
 def test_foreign_outside_or_ambiguous_records_block(self):
  for key in ('unresolved_API_kernel_records','outside_capture_launch_rowids','foreign_kernel_globalPids'):
   value=profiles();value['producer'][key]=[1];self.assertFalse(m.evaluate(value,'green112')['bounded_clean_capture_observations_ready'])
 def test_wrong_grant_mixed_context_or_missing_context_record_blocks(self):
  for change in ('grant','mixed','id'):
   value=profiles()
   if change=='grant':value['consumer']['worker_steps']['granted_sm_count']=132
   elif change=='mixed':value['consumer']['captured_green_context_ids']=[0,2]
   else:value['consumer']['worker_steps']['expected_green_context_id']=0
   result=m.evaluate(value,'green112');self.assertFalse(result['bounded_clean_capture_observations_ready'])
   if change=='grant':
    self.assertEqual(result['observations']['consumer']['required_sm_grant'],112)
    self.assertEqual(result['observations']['consumer']['observed_sm_grant'],132)
 def test_source_registration_is_mandatory_and_canonical_mutation_rejected(self):
  repo=self.root/'repo';(repo/'.git').mkdir(parents=True);(repo/'scripts').mkdir()
  script=repo/'scripts/h200_closed_worker_admission.py';script.write_bytes(m.SOURCE_AT_IMPORT)
  files={'scripts/h200_closed_worker_admission.py':m.sha(script)};identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
  self.assertEqual(m.source_admission(repo,files,identity,script)['numerical_identity'],identity)
  with self.assertRaises(AssertionError):m.source_admission(repo,files,identity,HERE/'candidate'/script.name)
  script.write_text('changed')
  with self.assertRaisesRegex(AssertionError,'source changed'):m.source_admission(repo,files,identity,script)
 def test_help_and_CPU_checks_do_not_import_GPU_libraries(self):
  result=subprocess.run([sys.executable,'-B',str(HERE/'candidate/h200_closed_worker_admission.py'),'--help'],capture_output=True,text=True,timeout=5)
  self.assertEqual(result.returncode,0);self.assertNotIn('torch',sys.modules);self.assertNotIn('pynvml',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)
