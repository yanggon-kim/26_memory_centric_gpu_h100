"""CPU rejection gates for the unactivated compiler artifact pilot."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from h200_compiler_artifacts import compilation_settings, actual_settings, export_artifacts


class CompilerArtifacts(unittest.TestCase):
    def test_actual_propagation_rejects_missing_flags_and_tensor_export(self):
        requested = compilation_settings(Path('/tmp/debug'),Path('/tmp/cache'))
        self.assertTrue(actual_settings(copy.deepcopy(requested),requested))
        for mutate in (lambda d:d['inductor_compile_config'].pop('trace.provenance_tracking_level'),
                       lambda d:d['inductor_compile_config'].update({'trace.save_real_tensors':True}),
                       lambda d:d.update(debug_dump_path='/tmp/other')):
            bad=copy.deepcopy(requested)
            mutate(bad)
            with self.assertRaises(AssertionError):
                actual_settings(bad,requested)

    def test_nonempty_version_only_map_is_not_an_origin_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'cache';src.mkdir()
            (src/'inductor_provenance_tracking_node_mappings.json').write_text(json.dumps({'version':2.0}))
            result=export_artifacts({'debug':src},root/'out')
            self.assertTrue(result['complete_export'])
            self.assertFalse(result['nonempty_mapping_exported'])
            self.assertEqual(len(result['mapping_files']),1)

    def test_budget_exhaustion_is_retained_and_cannot_pass_complete_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'cache';src.mkdir()
            (src/'a.py').write_text('1234');(src/'b.py').write_text('1234')
            result=export_artifacts({'debug':src},root/'out',max_bytes=4)
            self.assertFalse(result['complete_export'])
            self.assertEqual(result['copied_bytes'],4)
            self.assertEqual([r['disposition'] for r in result['rows']],['copied','text_byte_bound_exceeded'])
            result=export_artifacts({'debug':src},root/'count_out',max_files=1)
            self.assertFalse(result['complete_export'])
            self.assertEqual(result['rows'][-1]['disposition'],'file_count_bound_exceeded')

    def test_symlinks_rejected_and_generated_code_and_map_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'cache';src.mkdir()
            (src/'code.py').write_text('generated_code')
            (src/'inductor_provenance_tracking_node_mappings.json').write_text(json.dumps({'kernelToPost':{'kernel':['node']}}))
            (src/'external.json').symlink_to(root/'outside')
            result=export_artifacts({'debug':src},root/'out')
            self.assertFalse(result['complete_export'])
            self.assertTrue(result['nonempty_mapping_exported'])
            self.assertIn('rejected_symlink',[r['disposition'] for r in result['rows']])
            self.assertEqual((root/'out/debug/code.py').read_text(),'generated_code')


if __name__=='__main__':
    unittest.main()
