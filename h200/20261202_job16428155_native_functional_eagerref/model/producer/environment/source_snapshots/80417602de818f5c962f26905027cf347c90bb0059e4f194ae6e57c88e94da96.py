import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h200_finite_dispatch as dispatch
import h200_finite_entrypoint as entry
import h200_native_functional_campaign as campaign
import h200_priority_campaign as reporting
import h200_sealed_handoff as sealed
from archive_h200_priority import archive


class FiniteDispatch(unittest.TestCase):
    def args(self,**changes):
        value=dict(finite_distinct_first=True,context=16384,reference_engine='eager',spare_native_counter=False)
        return argparse.Namespace(**dict(value,**changes))

    def test_scope_refuses_graph_counter_and_other_shape(self):
        for changes in (dict(reference_engine='graph'),dict(spare_native_counter=True),dict(context=128)):
            with self.subTest(changes=changes),self.assertRaises(AssertionError):dispatch.scope(self.args(**changes))
        self.assertEqual(dispatch.admission(self.args()),2640)
        self.assertEqual(dispatch.admission(self.args(finite_distinct_first=False)),2400)

    def test_dispatch_uses_frozen_controller_and_distinct_current_pair_references(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);bases=[root/'gpu0',root/'gpu1']
            for i,base in enumerate(bases):
                base.mkdir();(base/'session.json').write_text(json.dumps(dict(python='owned-python',
                    gpu_uuid='GPU-'+str(i),frozen_source_identity='same',frozen_source_root=str(root/f'frozen{i}'))))
                role=root/'component'/('producer' if i==0 else 'consumer')
                role.mkdir(parents=True);(role/'session.json').write_bytes((base/'session.json').read_bytes())
            command=list(map(str,dispatch.command(root,root/'run',bases,root/'component')))
            self.assertEqual(command[:2],['owned-python',str(root/'frozen0/scripts/native_finite_campaign.py')])
            self.assertEqual(command.count('--source-session'),2)
            self.assertIn(str(root/'component/producer/session.json'),command)
            self.assertIn(str(root/'component/consumer/session.json'),command)
            self.assertNotIn(str(bases[0]/'session.json'),command)
            self.assertEqual(command[-5:],['--contexts','16368','16384','--generated-tokens','64'])

    def test_insufficient_budget_never_launches_reference_or_actor(self):
        with patch.object(campaign,'remaining',return_value=1919),patch.object(campaign,'stage') as stage:
            with self.assertRaises(AssertionError):dispatch.run(Path('/unused'),[],Path('/unused'),0)
            stage.assert_not_called()

    def test_entrypoint_preserves_pilot_failure(self):
        error=RuntimeError('first pilot failure')
        args=argparse.Namespace(preceding_job='16372520',continue_allocation=False)
        with patch.dict(os.environ,SLURM_JOB_ID='123'),patch.object(entry.subprocess,'run',side_effect=error):
            with self.assertRaisesRegex(RuntimeError,'first pilot failure'):entry.execute(args)

    def test_entrypoint_has_no_legacy_serialized_or_counter_flags(self):
        command=list(map(str,entry.core_command(argparse.Namespace(preceding_job='16372520'))))
        self.assertIn('--finite-distinct-first',command)
        self.assertNotIn('--spare-native-counter',command)

    def test_continuation_copies_sessions_without_repeating_pilots(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,SLURM_JOB_ID='123'):
            core=Path(folder)/'core'
            for i in range(2):
                base=core/f'gpu{i}';base.mkdir(parents=True)
                (base/'session.json').write_text(json.dumps(dict(slurm_job_id='123',gpu_uuid='GPU-'+str(i),
                    frozen_source_identity='same',allocation_end='2026-11-30T13:00:00+00:00')))
            root,end=entry.prepare_continuation(core)
            self.assertFalse(list((root/'control').iterdir()))
            self.assertEqual(json.loads((root/'gpu0/session.json').read_text()),json.loads((core/'gpu0/session.json').read_text()))
            with self.assertRaises(AssertionError):entry.prepare_continuation(core)

    def test_archive_publishes_only_open_handoff_and_preserves_sealed_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);root=repo/'h200/case';(root/'results').mkdir(parents=True)
            (repo/'.git').mkdir();(root/'analysis').mkdir()
            (root/'results/evidence.json').write_text('{"original":true}\n')
            (root/'analysis/report.md').write_text('original evidence\n')
            snapshots={};published=[]
            def digest_all():
                return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in root.rglob('*') if p.is_file()}
            def process(command,**kwargs):
                if command[0]=='git':return
                archive(root,repo/'archives')
                snapshots.update(digest_all())
            def publish(target,message):
                self.assertNotEqual(target,root);published.append(target)
                (target/'results/inventory.json').write_text('{}')
            with patch.object(reporting,'PACKAGE',repo),patch.object(reporting,'publish',side_effect=publish),patch.object(sealed.subprocess,'run',side_effect=process):
                target=sealed.archive_and_handoff(root,'test-python')
            self.assertEqual(snapshots,digest_all())
            self.assertEqual(published,[target])
            self.assertEqual(len(list((target/'results').glob('archive_transfer_*.json'))),1)

    def test_archive_failure_is_registered_outside_original_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);root=repo/'h200/case';(root/'results').mkdir(parents=True)
            (root/'results/original.json').write_text('{}')
            with patch.object(reporting,'PACKAGE',repo),patch.object(reporting,'publish') as publish,patch.object(reporting,'limitation') as limitation,patch.object(sealed.subprocess,'run',side_effect=RuntimeError('transfer failed')):
                with self.assertRaisesRegex(RuntimeError,'transfer failed'):sealed.archive_and_handoff(root)
            target=root.with_name('case_archive_handoff')
            self.assertEqual(publish.call_args.args[0],target)
            self.assertEqual(limitation.call_args.args[0],target)
            self.assertTrue((target/'results/failure.json').is_file())
            self.assertEqual([p.name for p in (root/'results').iterdir()],['original.json'])


if __name__=='__main__':unittest.main()
