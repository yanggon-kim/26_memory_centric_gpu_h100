"""CPU-only admission/launcher regressions; no GPU measurement claims."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'candidate'))
import h200_nsight_toolchain as toolchain
import native_finite_pair as pair


class ToolchainTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name).resolve()
        self.root = self.folder / 'bundle'
        self.root.mkdir()
        self.binary = self.root / 'nsys'
        self.version = 'NVIDIA Nsight Systems version 2026.6.1.251-fixture\n'
        self.binary.write_text('#!/usr/bin/python3\nprint(' + repr(self.version.rstrip()) + ')\n')
        self.binary.chmod(0o755)
        self.path = self.folder / 'plan.json'
        self.plan = dict(protocol=toolchain.PROTOCOL, tool_id='nsight-systems-cli-2026.6.1.251',
            package_sha256='0' * 64, bundle_root=str(self.root), nsys_relative='nsys',
            nsys_sha256=toolchain.sha(self.binary), version_stdout=self.version,
            files=[dict(path='nsys', kind='file', bytes=self.binary.stat().st_size, sha256=toolchain.sha(self.binary))])
        self.save()
        self.environment = patch.dict(os.environ, {'SLURM_JOB_ID': '12345'})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def save(self):
        self.path.write_text(json.dumps(self.plan))
        self.digest = toolchain.sha(self.path)

    def binding(self):
        return toolchain.admit(self.path, self.digest, '12345', socket.gethostname())

    def session(self, binding):
        return dict(slurm_job_id='12345', expected_hostname=socket.gethostname(),
                    cuda_home='/unchanged/cuda', python='/pinned/python',
                    frozen_source_root='/submitted/frozen', nsight_toolchain=binding)

    def test_valid_admission_used_by_actual_profile_composer(self):
        session = self.session(self.binding())
        original = ['/supervisor', '--gpu', '--', session['python'],
                    '/submitted/frozen/scripts/native_finite_actor.py', '--role', 'consumer']
        command = pair.eager_profile_command(original, session, self.folder / 'capture')
        self.assertIn(str(self.binary), command)
        self.assertNotIn('/unchanged/cuda/bin/nsys', command)
        self.assertIn('/submitted/frozen/scripts/h200_eager_native_capture.py', command)
        self.assertEqual(session['cuda_home'], '/unchanged/cuda')
        self.assertEqual(command[:3], ['/supervisor', '--gpu', '--finite-completion'])

    def test_legacy_session_keeps_original_profiler(self):
        self.assertEqual(toolchain.resolve({'cuda_home': '/legacy/cuda'}), '/legacy/cuda/bin/nsys')

    def test_partial_explicit_request_cannot_fall_back_to_legacy(self):
        for values in ({'nsight_toolchain_plan': self.path}, {'nsight_toolchain_sha256': self.digest}):
            with self.subTest(values=values), self.assertRaisesRegex(AssertionError, 'supplied together'):
                toolchain.requested_plan(SimpleNamespace(**values))

    def test_request_pair_and_legacy_absence(self):
        self.assertIsNone(toolchain.requested_plan(SimpleNamespace()))
        self.assertEqual(toolchain.requested_plan(SimpleNamespace(nsight_toolchain_plan=self.path,
                         nsight_toolchain_sha256=self.digest)), (self.path, self.digest))

    def test_tampered_manifest_rejected_without_fallback(self):
        session = self.session(self.binding())
        self.path.write_text(self.path.read_text() + '\n')
        with self.assertRaisesRegex(AssertionError, 'plan hash'):
            toolchain.resolve(session)

    def test_changed_binary_rejected_without_fallback(self):
        session = self.session(self.binding())
        self.binary.write_text(self.binary.read_text() + '# changed\n')
        with self.assertRaisesRegex(AssertionError, 'binary changed'):
            toolchain.resolve(session)

    def test_extra_bundle_file_rejected(self):
        (self.root / 'unexpected').write_text('changed bundle')
        with self.assertRaisesRegex(AssertionError, 'file set'):
            self.binding()

    def test_mismatched_job_rejected(self):
        session = self.session(self.binding())
        session['slurm_job_id'] = '12346'
        with self.assertRaises(AssertionError):
            toolchain.resolve(session)

    def test_binary_path_escape_rejected(self):
        self.plan['nsys_relative'] = '../nsys'
        self.save()
        with self.assertRaises(AssertionError):
            toolchain.load_plan(self.path, self.digest)

    def test_bundle_symlink_escape_rejected(self):
        (self.folder / 'outside').write_text('outside')
        (self.root / 'escape').symlink_to('../outside')
        self.plan['files'].append(dict(path='escape', kind='symlink', target='../outside'))
        self.save()
        with self.assertRaisesRegex(AssertionError, 'escapes bundle'):
            self.binding()

    def test_wrong_actual_version_rejected(self):
        self.binary.write_text('#!/usr/bin/python3\nprint("unexpected version")\n')
        self.plan['nsys_sha256'] = toolchain.sha(self.binary)
        self.plan['files'][0].update(bytes=self.binary.stat().st_size, sha256=toolchain.sha(self.binary))
        self.save()
        with self.assertRaises(AssertionError):
            self.binding()


if __name__ == '__main__':
    unittest.main()
