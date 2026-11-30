"""Two real snapshot directories are valid; mutable or mixed sources are not."""
import copy
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
from native_finite_actor import pair_frozen_guard


class PairSnapshotGuard(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.sessions={}
        for role in ('producer','consumer'):
            path=self.root/role/'frozen/NUM/scripts';path.mkdir(parents=True)
            (path/'controller.py').write_text('same immutable controller bytes\n')
            self.sessions[role]={'frozen_source_root':str(path.parent),'frozen_source_identity':'NUM',
                'slurm_job_id':'123','expected_hostname':socket.gethostname()}
        self.script=self.root/'producer/frozen/NUM/scripts/controller.py'
        self.env=patch.dict(os.environ,SLURM_JOB_ID='123');self.env.start();self.addCleanup(self.env.stop)

    def test_distinct_same_source_role_paths_are_valid_from_either_role(self):
        for role in self.sessions:
            script=Path(self.sessions[role]['frozen_source_root'])/'scripts/controller.py'
            result=pair_frozen_guard(script,self.sessions)
            self.assertEqual(set(result['verified_role_copies']),{'producer','consumer'})
            self.assertEqual(result['source_identity'],'NUM')
            self.assertNotEqual(*result['verified_role_copies'].values())

    def test_mutable_candidate_path_is_rejected_before_identity_or_file_access(self):
        mutable=self.root/'candidate/controller.py'
        with self.assertRaisesRegex(AssertionError,'controller must run from one submitted frozen'):
            pair_frozen_guard(mutable,{r:{'frozen_source_root':s['frozen_source_root']} for r,s in self.sessions.items()})

    def test_changed_peer_bytes_fail_with_same_declared_identity(self):
        peer=Path(self.sessions['consumer']['frozen_source_root'])/'scripts/controller.py'
        peer.write_text('changed')
        with self.assertRaisesRegex(AssertionError,'paired frozen controller bytes differ'):
            pair_frozen_guard(self.script,self.sessions)

    def test_missing_peer_controller_fails(self):
        (Path(self.sessions['consumer']['frozen_source_root'])/'scripts/controller.py').unlink()
        with self.assertRaises(FileNotFoundError):pair_frozen_guard(self.script,self.sessions)

    def test_mixed_or_empty_source_identity_fails(self):
        for identity in ('other',''):
            sessions=copy.deepcopy(self.sessions);sessions['consumer']['frozen_source_identity']=identity
            with self.subTest(identity=identity),self.assertRaisesRegex(AssertionError,'identities differ or are empty'):
                pair_frozen_guard(self.script,sessions)

    def test_either_role_wrong_job_or_host_fails(self):
        for role in self.sessions:
            for key,value in (('slurm_job_id','old'),('expected_hostname','wrong-node')):
                sessions=copy.deepcopy(self.sessions);sessions[role][key]=value
                with self.subTest(role=role,key=key),self.assertRaises(AssertionError):
                    pair_frozen_guard(self.script,sessions)

    def test_missing_role_fails(self):
        with self.assertRaises(AssertionError):pair_frozen_guard(self.script,{'producer':self.sessions['producer']})


if __name__=='__main__':unittest.main()
