"""CPU-only provenance rejection contracts; no real Slurm/archive/GPU evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('phase_provenance', HERE/'read_phase_provenance.py')
reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)


class ProvenanceContracts(unittest.TestCase):
    def test_missing_terminal_step_rejected(self):
        with self.assertRaises(AssertionError):reader.complete_terminal('17|COMPLETED|0:0\n17.extern|COMPLETED|0:0\n','17')
        self.assertEqual(len(reader.complete_terminal('17|COMPLETED|0:0\n17.batch|COMPLETED|0:0\n17.extern|COMPLETED|0:0\n17.0|COMPLETED|0:0\n','17')),4)

    def test_parent_admission_pins_private_source_epoch_and_UUID_role(self):
        declaration={'numerical_identity':'epoch','orchestration_files':{'parent.py':'hash'}}
        admission={'job_id':'17','numerical_source_identity':'epoch','orchestration_files':{'parent.py':'hash'},'uuid_roles':{'producer_clock':'GPU-owned'}}
        reader.parent_source_contract(admission,declaration,'17','producer_clock','GPU-owned')
        for change in ({'numerical_source_identity':'wrong'},{'orchestration_files':{'parent.py':'changed'}},{'uuid_roles':{'producer_clock':'GPU-foreign'}}):
            with self.subTest(change=change),self.assertRaises(AssertionError):reader.parent_source_contract(dict(admission,**change),declaration,'17','producer_clock','GPU-owned')

    def fixture(self, acquisition=None):
        files = {'scripts/'+name:'a'*64 for name in
                 (reader.ENTRY, 'h200_producer_compute_clock_pilot.py', 'h200_session.py',
                  'shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py')}
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        declaration = dict(numerical_files=files, numerical_identity=identity)
        session = dict(python='/env/python', frozen_source_root='/frozen',
                       gpu_uuid='GPU-owned', frozen_source_identity=identity)
        root = Path('/runroot')
        label = 'producer_compute_memory_control' if acquisition is None else 'producer_compute_phase_a'+str(acquisition)
        entry = 'shoreline_native.py' if acquisition is None else reader.ENTRY
        command = ['/env/python', '/frozen/scripts/'+entry, '--gpu-uuid', 'GPU-owned']
        if acquisition is None:
            command += ['--output', str(root/'runs'/label), '--acquisition', '0',
                        '--fraction', '1.0', '--pilot', '--profile-case', 'stream_512mib']
        else:
            command += ['--acquisition', str(acquisition), '--output', str(root/'runs'/label)]
        process = dict(command=command, status='complete', exit_code=0, pid=100,
                       source_freeze_identity=identity, actual_loaded_supervisor_source_sha256='a'*64,
                       script_sha256={Path(n).name:d for n,d in files.items()})
        return declaration, session, root, label, process

    def test_running_parent_and_steps_rejected(self):
        for raw in ('17|RUNNING|0:0\n', '17|COMPLETED|0:0\n17.extern|RUNNING|0:0\n',
                    '170|COMPLETED|0:0\n', '17|COMPLETED|0:0\n17|FAILED|1:0\n'):
            with self.subTest(raw=raw), self.assertRaises(AssertionError):reader.terminal(raw, '17')
        self.assertEqual(len(reader.terminal('17|PREEMPTED|0:0\n17.extern|CANCELLED by 1|0:15\n', '17')), 2)

    def test_nonterminal_accounting_precedes_run_input_reads(self):
        root = Mock(); root.resolve.side_effect = RuntimeError('must not inspect inputs')
        with patch.object(reader.subprocess, 'check_output', return_value='17|PENDING|0:0\n'):
            with self.assertRaises(AssertionError):reader.review(root, root, '17', 'phase', root)
        root.resolve.assert_not_called()

    def test_timeout_does_not_make_accounting_terminal(self):
        root = Mock()
        with patch.object(reader.subprocess, 'check_output', side_effect=reader.subprocess.TimeoutExpired('sacct', 25)):
            with self.assertRaises(reader.subprocess.TimeoutExpired):reader.review(root, root, '17', 'phase', root)
        root.resolve.assert_not_called()

    def test_source_identity_and_exact_complete_map_required(self):
        declaration, _, _, _, _ = self.fixture(); files = declaration['numerical_files']
        self.assertEqual(reader.source_contract(declaration, files), declaration['numerical_identity'])
        actual = copy.deepcopy(files); actual['scripts/foreign.py'] = 'b'*64
        with self.assertRaises(AssertionError):reader.source_contract(declaration, actual)
        declaration['numerical_identity'] = 'wrong'
        with self.assertRaises(AssertionError):reader.source_contract(declaration, files)

    def test_exact_command_and_loaded_supervisor_required(self):
        for acquisition in (None, 0, 1, 2):
            d, s, root, label, process = self.fixture(acquisition)
            reader.process_contract(process, s, root, label, acquisition, d['numerical_files'])
            for change in ({'command':process['command']+['--profile']},
                           {'actual_loaded_supervisor_source_sha256':'wrong'}, {'pid':True},
                           {'source_freeze_identity':'wrong'}, {'exit_code':1}):
                broken = dict(process, **change)
                with self.subTest(acquisition=acquisition,change=change), self.assertRaises(AssertionError):
                    reader.process_contract(broken, s, root, label, acquisition, d['numerical_files'])

    def test_complete_source_snapshots_declaration_required(self):
        d, s, root, label, process = self.fixture(0)
        process['script_sha256'].pop('shoreline_green.py')
        with self.assertRaises(AssertionError):reader.process_contract(process, s, root, label, 0, d['numerical_files'])

    def test_archive_member_map_rejects_extra_or_modified_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); root = base/'run'; root.mkdir()
            file = root/'raw.json'; file.write_text('{}')
            manifest = root/'manifest.json'; receipt = root/'receipt.json'
            manifest.write_text(json.dumps(dict(files=[dict(path='raw.json',sha256=reader.sha(file))])))
            receipt.write_text(json.dumps(dict(source_manifest=str(manifest))))
            helper = Mock(); helper.verify_archive.return_value = dict(receipt=str(receipt))
            _, inputs = reader.seal(root, helper); self.assertEqual(len(inputs), 3)
            file.write_text('{"changed":true}')
            with self.assertRaises(AssertionError):reader.seal(root, helper)
            file.write_text('{}'); (root/'extra').write_text('unarchived')
            with self.assertRaises(AssertionError):reader.seal(root, helper)

    def test_archive_symlink_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'link').symlink_to('/tmp')
            with self.assertRaises(AssertionError):reader.seal(root, Mock())


if __name__ == '__main__':unittest.main()
