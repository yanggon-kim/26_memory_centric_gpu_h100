"""CPU publishing contracts in disposable Git indexes; no network or GPU."""
import ast
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('candidate_checkpoint',HERE/'candidate/checkpoint_h200.py')
checkpoint=importlib.util.module_from_spec(spec);spec.loader.exec_module(checkpoint)


class Staging(unittest.TestCase):
    def test_many_paths_use_one_literal_NUL_command_and_cleanup(self):
        paths=['data/row '+str(i)+'.json' for i in range(301)];calls=[];temporary=[]
        def fake(*args):
            calls.append(args);self.assertEqual(args[:2],('add','-f'));self.assertEqual(args[-1],'--pathspec-file-nul')
            filename=Path(args[2].split('=',1)[1]);temporary.append(filename)
            actual=filename.read_bytes().split(b'\0');self.assertEqual(actual[-1],b'')
            self.assertEqual(actual[:-1],[(':(literal)'+name).encode() for name in paths])
        with patch.object(checkpoint,'git',side_effect=fake):checkpoint.stage_selected(paths)
        self.assertEqual(len(calls),1);self.assertFalse(temporary[0].exists())
    def test_empty_selection_does_not_stage_anything(self):
        with patch.object(checkpoint,'git') as git:checkpoint.stage_selected([])
        git.assert_not_called()
    def test_git_failure_keeps_error_and_cleans_only_temp_pathspec(self):
        temporary=[]
        def failed(*args):
            temporary.append(Path(args[2].split('=',1)[1]));raise RuntimeError('fixture Git failure')
        with patch.object(checkpoint,'git',side_effect=failed):
            with self.assertRaisesRegex(RuntimeError,'fixture Git failure'):checkpoint.stage_selected(['evidence.json'])
        self.assertFalse(temporary[0].exists())
    def test_real_git_preserves_spaces_newlines_unicode_literal_globs_and_ignored_files(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','-q',str(repo)],check=True)
            (repo/'.gitignore').write_text('*.log\n')
            names=['normal.json','has spaces.md','literal[abc].txt','line\nbreak.txt','micro_µ.txt','ignored.log',':(glob)unrelated*.json']
            for name in names:(repo/name).write_text('CPU fixture evidence\n')
            (repo/'literala.txt').write_text('must remain unstaged\n')
            (repo/'unrelated_extra.json').write_text('must remain unstaged\n')
            with patch.object(checkpoint,'PACKAGE',repo):checkpoint.stage_selected(names)
            staged=subprocess.check_output(['git','ls-files','-z'],cwd=repo).decode().split('\0')[:-1]
            self.assertEqual(set(staged),set(names));self.assertNotIn('.gitignore',staged)
    def test_actual_staged_object_secret_rejection_is_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','-q',str(repo)],check=True)
            (repo/'record.json').write_text('hf_'+''.join('A' for _ in range(30)))
            with patch.object(checkpoint,'PACKAGE',repo):
                checkpoint.stage_selected(['record.json'])
                with self.assertRaisesRegex(RuntimeError,'Secret pattern'):checkpoint.scan_staged(repo)
    def test_git_retry_scan_and_remote_verification_functions_byte_semantics_unchanged(self):
        repo=next(p for p in HERE.parents if (p/'.git').is_dir())
        old=ast.parse((repo/'scripts/checkpoint_h200.py').read_text())
        new=ast.parse((HERE/'candidate/checkpoint_h200.py').read_text())
        for name in ('git','scan_staged','verify_remote_commit'):
            before=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
            after=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(before,include_attributes=False),ast.dump(after,include_attributes=False),name)


if __name__=='__main__':unittest.main(verbosity=2)
