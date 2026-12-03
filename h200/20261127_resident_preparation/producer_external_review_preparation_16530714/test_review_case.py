import ast
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
import review_case as reader

class Review(unittest.TestCase):
    def test_complete_source_epoch_rejects_changed_or_added_code(self):
        import tempfile,json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'scripts').mkdir();path=root/'scripts/example.py';path.write_text('original')
            files={'scripts/example.py':reader.digest(path)}
            identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
            declaration=dict(complete_source_identity=identity,files=files)
            with patch.object(reader,'REPO',root),patch.object(reader,'NUM',identity):
                reader.verify_source_epoch(declaration)
                path.write_text('changed')
                with self.assertRaisesRegex(AssertionError,'epoch changed'):reader.verify_source_epoch(declaration)
                path.write_text('original');(root/'scripts/extra.py').write_text('added')
                with self.assertRaisesRegex(AssertionError,'epoch changed'):reader.verify_source_epoch(declaration)

    def test_source_declaration_label_cannot_substitute_for_its_digest(self):
        with patch.object(reader,'NUM','claimed'):
            with self.assertRaisesRegex(AssertionError,'identity mismatch'):
                reader.verify_source_epoch(dict(complete_source_identity='claimed',files={}))

    def test_live_parent_refused_before_any_run_access(self):
        with patch.object(reader.subprocess,'check_output',return_value='16530714|RUNNING|0:0\n'):
            with self.assertRaisesRegex(AssertionError,'terminal'):reader.verify(Path('/never-read'),'pilot')
    def test_other_terminal_job_does_not_admit_this_job(self):
        with patch.object(reader.subprocess,'check_output',return_value='123|COMPLETED|0:0\n'):
            with self.assertRaisesRegex(AssertionError,'terminal'):reader.terminal()
    def test_preempted_is_terminal_not_scientific_success(self):
        with patch.object(reader.subprocess,'check_output',return_value='16530714|PREEMPTED|0:15\n'):
            self.assertEqual(reader.terminal()[1],'PREEMPTED')
    def test_original_validation_prefix_is_preserved(self):
        def prefix(path):
            tree=ast.parse(path.read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='review')
            stop=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets))
            return ast.dump(ast.Module(body=function.body[:stop+1],type_ignores=[]),include_attributes=False)
        self.assertEqual(prefix(reader.REPO/'scripts/h200_review_producer_timing.py'),prefix(reader.HERE/'pilot_reader.py'))
    def test_pure_review_has_no_original_report_or_limitation_writes(self):
        tree=ast.parse((reader.HERE/'pilot_reader.py').read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='review')
        names={n.func.id if isinstance(n.func,ast.Name) else n.func.attr if isinstance(n.func,ast.Attribute) else '' for n in ast.walk(function) if isinstance(n,ast.Call)}
        self.assertFalse(names & {'write','write_text','write_bytes','publish','limitation','open'})
    def test_local_input_drift_from_verified_archive_manifest_rejected(self):
        import tempfile,json
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'data.txt').write_text('changed')
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(files=[dict(path='data.txt',sha256=hashlib.sha256(b'original').hexdigest())])))
            receipt=root/'receipt.json';receipt.write_text(json.dumps(dict(source_manifest=str(manifest))))
            with self.assertRaisesRegex(AssertionError,'differs from archive manifest'):
                reader.sealed_snapshot(root,dict(receipt=str(receipt)))
    def test_portable_certificate_checker_is_the_existing_stricter_reader(self):
        module=reader.load_module('cpu_pure_pilot',reader.HERE/'pilot_reader.py')
        from h200_review_producer_quant import certificate_dependencies
        self.assertIs(module.checked_certificate,certificate_dependencies)

if __name__=='__main__':unittest.main()
