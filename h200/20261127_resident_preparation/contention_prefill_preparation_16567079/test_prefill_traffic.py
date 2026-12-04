"""CPU profiler-scope contracts, no counter or GPU qualification."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from prefill_traffic import counter_command
class CounterScope(unittest.TestCase):
    def fixture(self):return NS(cuda=Path('/cuda'),py=Path('/python'),script=Path('/frozen/scripts'),uuid='owned')
    def test_original_clock_cache_and_exact_prefill_range_preserved(self):
        cmd=list(map(str,counter_command(self.fixture(),Path('/cfg'),Path('/out'),Path('/rep'),2,'chunk256')))
        for flag,value in (('--replay-mode','app-range'),('--clock-control','none'),('--cache-control','none'),('--nvtx-include','prefill_selected/'),('--gpu-uuid','owned'),('--profile-condition','chunk256'),('--acquisition','2')):self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertNotIn('--full-conditions',cmd);self.assertIn('--external-profiler',cmd)
        self.assertEqual(set(cmd[cmd.index('--metrics')+1].split(',')),{'dram__bytes_read.sum','dram__bytes_write.sum','gpu__time_duration.sum','lts__t_bytes.sum'})
    def test_unplanned_arm_or_acquisition_rejected(self):
        for acquisition,arm in ((3,'whole'),(0,'chunk1024')):
            with self.assertRaises(AssertionError):counter_command(self.fixture(),Path('/cfg'),Path('/out'),Path('/rep'),acquisition,arm)
if __name__=='__main__':unittest.main()
