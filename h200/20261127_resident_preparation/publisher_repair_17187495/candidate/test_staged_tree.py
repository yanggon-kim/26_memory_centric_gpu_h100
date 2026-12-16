import subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import checkpoint_h200 as c

class StagedTree(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.r=Path(self.temp.name)
  self.g('init','-q','-b','codex/h200-phase01');self.g('config','user.name','CPU fixture');self.g('config','user.email','cpu@example.invalid')
  (self.r/'retained').write_text('old');self.g('add','.');self.g('commit','-qm','initial')
  self.original=self.g('rev-parse','HEAD').strip()
 def g(self,*args):return subprocess.check_output(['git',*args],cwd=self.r,text=True,stderr=subprocess.DEVNULL)
 def commit(self):
  with patch.object(c,'PACKAGE',self.r):return c.commit_staged_tree('CPU staged tree\n\nExact evidence')
 def test_exact_staged_bytes_and_unstaged_content_excluded(self):
  (self.r/'retained').write_text('staged');self.g('add','retained');(self.r/'retained').write_text('unstaged')
  result=self.commit();self.assertEqual(self.g('show',result+':retained'),'staged')
  self.assertEqual((self.r/'retained').read_text(),'unstaged');self.assertEqual(self.g('rev-parse','HEAD').strip(),result)
  self.assertEqual(self.g('rev-parse',result+'^').strip(),self.original)
 def test_actual_cli_local_remote_and_receipt(self):
  import sys,json,io,contextlib
  for folder in ('scripts','docs','h200/case/results'):(self.r/folder).mkdir(parents=True,exist_ok=True)
  (self.r/'h200/README.md').write_text('CPU fixture')
  (self.r/'docs/h200_measurement_limitations_20261125.md').write_text('CPU fixture')
  (self.r/'h200/case/results/measurement.json').write_text('{"CPU_fixture":true}')
  bare=self.r/'bare.git';self.g('init','--bare','-q',str(bare));self.g('remote','add','origin',str(bare))
  args=['checkpoint','--root',str(self.r/'h200/case'),'--message','CPU CLI integration','--commit-protocol','staged_tree_v1','--push']
  output=io.StringIO()
  with patch.object(c,'PACKAGE',self.r),patch.object(sys,'argv',args),contextlib.redirect_stdout(output):c.main()
  result=json.loads(output.getvalue().splitlines()[-1]);self.assertTrue(result['remote_verified'])
  self.assertEqual(result['commit_protocol'],'staged_tree_v1');self.assertEqual(result['commit'],self.g('rev-parse','HEAD').strip())
  self.assertEqual(result['commit'],self.g('ls-remote','origin','refs/heads/codex/h200-phase01').split()[0])
 def test_empty_change_leaves_parent(self):self.assertEqual(self.commit(),self.original)
 def test_secret_rejected_before_branch_change(self):
  (self.r/'retained').write_text('hf_'+'X'*30);self.g('add','retained')
  with self.assertRaisesRegex(RuntimeError,'publication refused'):self.commit()
  self.assertEqual(self.g('rev-parse','HEAD').strip(),self.original)
 def test_deletion_rename_binary_and_newline_path(self):
  self.g('mv','retained','new\nname');(self.r/'binary').write_bytes(b'\0\xffclean');self.g('add','binary')
  result=self.commit();self.assertEqual(self.g('show',result+':new\nname'),'old')
  self.assertNotIn('retained',self.g('ls-tree','--name-only',result))
 def test_concurrent_branch_advance_is_preserved(self):
  (self.r/'retained').write_text('new');self.g('add','retained');real=c.git
  advanced=self.g('commit-tree',self.g('rev-parse','HEAD^{tree}').strip(),'-p',self.original,'-m','concurrent').strip()
  def raced(*args):
   if args[0]=='update-ref':self.g('update-ref','refs/heads/codex/h200-phase01',advanced,self.original)
   return real(*args)
  with patch.object(c,'PACKAGE',self.r),patch.object(c,'git',side_effect=raced):
   with self.assertRaises(subprocess.CalledProcessError):c.commit_staged_tree('CPU rejected race')
  self.assertEqual(self.g('rev-parse','HEAD').strip(),advanced)
 def test_mutation_during_scan_is_rejected(self):
  (self.r/'retained').write_text('new');self.g('add','retained');real=c.scan_staged
  def changed(package):
   real(package);(self.r/'extra').write_text('late');self.g('add','extra')
  with patch.object(c,'scan_staged',side_effect=changed):
   with self.assertRaisesRegex(AssertionError,'index changed'):self.commit()
  self.assertEqual(self.g('rev-parse','HEAD').strip(),self.original)
 def test_post_commit_hook_preserved(self):
  import os
  hook=self.r/'.git/hooks/post-commit';hook.write_text('#!/bin/sh\nprintf passed > hook_observed\n');hook.chmod(0o700)
  (self.r/'retained').write_text('new');self.g('add','retained');self.commit()
  self.assertEqual((self.r/'hook_observed').read_text(),'passed')
 def test_pre_commit_hook_cannot_be_bypassed(self):
  hook=self.r/'.git/hooks/pre-commit';hook.write_text('#!/bin/sh\nexit 0\n');hook.chmod(0o700)
  (self.r/'retained').write_text('new');self.g('add','retained')
  with self.assertRaisesRegex(AssertionError,'cannot bypass'):self.commit()
  self.assertEqual(self.g('rev-parse','HEAD').strip(),self.original)
 def test_failed_post_commit_is_reported_without_reverting_commit(self):
  hook=self.r/'.git/hooks/post-commit';hook.write_text('#!/bin/sh\nexit 1\n');hook.chmod(0o700)
  (self.r/'retained').write_text('new');self.g('add','retained')
  with self.assertRaises(subprocess.CalledProcessError):self.commit()
  self.assertNotEqual(self.g('rev-parse','HEAD').strip(),self.original)
 def test_other_branch_rejected(self):
  self.g('checkout','-qb','wrong')
  with self.assertRaises(AssertionError):self.commit()
 def test_detached_head_rejected(self):
  self.g('checkout','--detach','-q')
  with self.assertRaises(subprocess.CalledProcessError):self.commit()

if __name__=='__main__':unittest.main()
