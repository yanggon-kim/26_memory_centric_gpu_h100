import unittest
from native_finite_pair import ready_start


class StartBarrier(unittest.TestCase):
    def fixture(self):
        pair=dict(job_id='123',hostname='node',roles={'producer':dict(gpu_uuid='GPU-a'),'consumer':dict(gpu_uuid='GPU-b')})
        ready={role:dict(pair_sha256='a'*64,job_id='123',gpu_uuid=value['gpu_uuid']) for role,value in pair['roles'].items()}
        return pair,ready

    def test_common_host_clock_origin_after_both_ready(self):
        pair,ready=self.fixture();result=ready_start(pair,'a'*64,ready,'123','node',800)
        self.assertEqual(result['start_monotonic_ns'],5_000_000_800)
        self.assertEqual(result['pair_sha256'],'a'*64)

    def test_missing_or_stale_peer_refuses_start(self):
        for variant in ('missing','descriptor','GPU','job','host'):
            with self.subTest(variant=variant),self.assertRaises(AssertionError):
                pair,ready=self.fixture()
                if variant=='missing':ready.pop('consumer')
                if variant=='descriptor':ready['consumer']['pair_sha256']='b'*64
                if variant=='GPU':ready['consumer']['gpu_uuid']='GPU-a'
                if variant=='job':ready['consumer']['job_id']='old'
                if variant=='host':pair['hostname']='other'
                ready_start(pair,'a'*64,ready,'123','node',800)


if __name__=='__main__':unittest.main(verbosity=2)
