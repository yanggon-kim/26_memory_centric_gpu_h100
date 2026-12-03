"""CPU rejection contracts for the new allocation and finite clock reader."""
import copy
import datetime as dt
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from finite_review import clocks, expected_combinations
from allocation_entrypoint import allocation_gate


class ClockWindows(unittest.TestCase):
    def fixture(self):
        h = dict(sm_clock_mhz=1980, memory_clock_mhz=3201)
        return [dict(start_unix_ns=100, end_unix_ns=200,
                     hardware_before=h.copy(), hardware_after=h.copy())], [dict(unix_ns=150, **h)]

    def test_every_endpoint_and_interior_excursion_is_retained(self):
        traces, samples = self.fixture()
        self.assertTrue(clocks(traces, samples)['passed'])
        samples.append(dict(unix_ns=160, sm_clock_mhz=810, memory_clock_mhz=3201))
        self.assertFalse(clocks(traces, samples)['passed'])
        traces, samples = self.fixture()
        traces[0]['hardware_after']['sm_clock_mhz'] = 1200
        self.assertFalse(clocks(traces, samples)['passed'])

    def test_missing_clock_coverage_or_endpoints_rejected(self):
        traces, samples = self.fixture()
        with self.assertRaises(AssertionError): clocks(traces, [])
        traces[0]['hardware_before'] = None
        with self.assertRaises(AssertionError): clocks(traces, samples)

    def test_idle_outside_trace_is_not_an_interior_sample(self):
        traces, samples = self.fixture()
        samples.append(dict(unix_ns=201, sm_clock_mhz=810, memory_clock_mhz=3201))
        self.assertTrue(clocks(traces, samples)['passed'])

    def test_fixed_full_policy_acquisition_requires_every_phase_arm(self):
        rows = expected_combinations()
        self.assertEqual(len(rows), 39)
        self.assertEqual(sum(r[0] == 'judging' for r in rows), 30)
        self.assertEqual({r[2] for r in rows}, {'whole_separate', 'chunked_separate', 'chunked_mixed'})


class Allocation(unittest.TestCase):
    def fixture(self):
        now = dt.datetime(2026, 12, 3, 12).timestamp()
        fields = dict(JobId='123', JobState='RUNNING', UserId='jkim4112(3449576)',
                      NodeList='owned', AllocTRES='gres/gpu=2,gres/gpu:h200=2',
                      EndTime=dt.datetime.fromtimestamp(now+8000).isoformat())
        return fields, now

    def test_ownership_gpu_count_and_budget_are_required(self):
        fields, now = self.fixture()
        self.assertEqual(allocation_gate(fields, '123', 'owned.pace', 3449576, now), now+7100)
        for key, value in [('JobState', 'PENDING'), ('NodeList', 'other'),
                           ('AllocTRES', 'gres/gpu=4,gres/gpu:h200=4'),
                           ('EndTime', dt.datetime.fromtimestamp(now+6000).isoformat())]:
            altered = dict(fields, **{key: value})
            with self.assertRaises(AssertionError):
                allocation_gate(altered, '123', 'owned.pace', 3449576, now)


if __name__ == '__main__': unittest.main()
