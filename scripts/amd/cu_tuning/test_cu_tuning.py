"""CPU tests for the campaign's analysis, placement and candidate logic: python3.12 -m unittest test_cu_tuning"""
import collections
import importlib
import json
import sys
import types
import unittest
from unittest import mock

import analyze as A


def run(ms, start=0, blocks=10, exact=True, clk=(2000, 2000), drop=()):
    tr = [dict(arm=a, block=b, wall_ms=v * (1 + 0.001 * ((b * 7 + len(a)) % 5)), tok_s=1, exact=exact, steps=20, t0=b, t1=b + .5,
               clk=dict(n=9, gmin=clk[0], gmax=clk[1], gmed=clk[0], umin=1300, umax=1300, p=500)) for b in range(blocks) for a, v in ms.items() if (a, b) not in drop]
    return dict(path=f's{start}', env=dict(cus=304, device='X'), eng=dict(model='m', B=8, L=4096), trials=tr, status='done')


class Stats(unittest.TestCase):
    def test_pairing_drops_incomplete_blocks_only(self):
        p = A.pair([run({'T_F': 1, 'T_152': 1.1}, drop={('T_F', 3)})], 'T_152', 'T_F')
        self.assertEqual(len(p[0]), 9)

    def test_ratio_and_interval(self):
        r = A.ratio_ci(A.pair([run({'a': 1.04, 'b': 1.0}, s) for s in range(3)], 'a', 'b'), 500)
        self.assertAlmostEqual(r['ratio'], 1.04, 2)
        self.assertLessEqual(r['lo'], r['ratio'])
        self.assertEqual((r['starts'], r['pairs']), (3, 30))

    def test_interval_is_deterministic(self):
        p = A.pair([run({'a': 1.04, 'b': 1.0}, s) for s in range(3)], 'a', 'b')
        self.assertEqual(A.ratio_ci(p, 300), A.ratio_ci(p, 300))

    def test_unequal_blocks_agree_with_vectorized_path(self):
        p = A.pair([run({'a': 1.04, 'b': 1.0}, s) for s in range(3)], 'a', 'b')
        q = {k: v[:9] if k == 0 else v for k, v in p.items()}
        x, y = A.ratio_ci(p, 2000), A.ratio_ci(q, 2000)
        self.assertAlmostEqual(x['lo'], y['lo'], 2)
        self.assertAlmostEqual(x['hi'], y['hi'], 2)

    def test_start_variation_widens_interval(self):
        f = lambda v: A.ratio_ci(A.pair([run({'a': x, 'b': 1.0}) for x in v], 'a', 'b'), 500)
        a, b = f([1.04] * 3), f([1.0, 1.04, 1.08])
        self.assertGreater(b['hi'] - b['lo'], a['hi'] - a['lo'])

    def test_threshold_is_unrounded(self):
        d = dict(starts=3, pairs=30, lo=1.0)
        self.assertEqual(A.verdict(dict(d, hi=1.05)), 'pass')
        self.assertEqual(A.verdict(dict(d, hi=1.050001)), 'inconclusive')
        self.assertEqual(A.verdict(dict(d, lo=1.050001, hi=1.06)), 'fail')
        self.assertEqual(A.verdict(dict(d, starts=2, hi=1.0)), 'incomplete')

    def test_clock_gate(self):
        self.assertTrue(A.clock_gate([run({'a': 1}, clk=(2000, 2100))], ('a',))['ok'])
        self.assertFalse(A.clock_gate([run({'a': 1}, clk=(2000, 2101))], ('a',))['ok'])
        r = run({'a': 1})
        r['trials'][0]['clk'] = None
        self.assertFalse(A.clock_gate([r], ('a',))['ok'])

    def test_clock_window(self):
        r = run({'a': 1}, blocks=1)
        A.add_clock(r, [dict(t=t / 10, current_gfxclks=[1000 + t, 0, 65535], current_uclk=1300, current_socket_power=5) for t in range(-3, 12)])
        self.assertEqual((r['trials'][0]['clk']['gmin'], r['trials'][0]['clk']['gmax'], r['trials'][0]['clk']['n']), (1000, 1005, 6))

    def test_stream_gate_uses_pretest_only(self):
        r = run({'T_F': 1, 'T_128': 1, 'S_128': 9})
        r['variants'] = {'T_F': dict(info=dict(stream_us=[[2.1, 3.9]])), 'T_128': dict(info=dict(stream_us=[[2.7, 33.0], [2.7, 8.4]])), 'S_128': dict(info=dict(stream_us=[[2.7, 30.0], [2.7, 4.0]]))}
        self.assertEqual(list(A.stream_gate(r)), ['T_128'])
        self.assertEqual({x['arm'] for x in r['trials']}, {'T_F', 'S_128'})

    def test_superseded_choice_dropped_only_for_that_count(self):
        k = lambda p: dict(proj=p, attn=['stock'])
        r = [run({'T_F': 1, 'T_152': 1, 'X_152': 1, 'T_128': 1, 'S_128': 1}, s) for s in range(2)]
        for i, x in enumerate(r):
            x['env']['t'] = i
            x['eng']['lock'] = dict(counts={'304': k('f'), '152': k('a'), '128': k('old' if i == 0 else 'new')})
        A.choice_gate(r)
        self.assertEqual({t['arm'] for t in r[0]['trials']}, {'T_F', 'T_152', 'X_152', 'S_128'})
        self.assertEqual(len({t['arm'] for t in r[1]['trials']}), 5)

    def test_inexact_tokens_are_reported_not_filtered(self):
        c = A.cell([run({'S_F': 1, 'T_F': 1, 'T_152': 1}, s, exact=s != 0) for s in range(3)], 200)
        self.assertEqual((c['arms']['T_152']['exact'], c['arms']['T_152']['trials']), (20, 30))
        self.assertEqual(c['smallest_pass'], 152)


class Placement(unittest.TestCase):
    def setUp(self):
        t = mock.MagicMock()
        with mock.patch.dict(sys.modules, {'torch': t}), mock.patch('ctypes.CDLL', lambda *_: mock.MagicMock()):
            sys.modules.pop('culib', None)
            self.c = importlib.import_module('culib')
        # mask bit i on XCD i % 8; engines filled round-robin: 304 CUs = 8 XCD x (10+10+9+9)
        self.m = {i: (i % 8) << 8 | (i // 8 % 4) << 5 | i // 32 for i in range(304)}

    def tearDown(self):
        sys.modules.pop('culib', None)

    def test_balanced(self):
        for n in (264, 224, 192, 160, 152, 128, 112, 80):
            for alt in (False, True):
                i = self.c.balanced(n, 304, self.m, alt)
                self.assertEqual(len(set(i)), n)
                x = collections.Counter(self.m[k] >> 8 for k in i)
                self.assertEqual(set(x.values()), {n // 8})
                s = collections.Counter((self.m[k] >> 8, self.m[k] >> 5 & 7) for k in i)
                self.assertLessEqual(max(s.values()) - min(s.values()), 1 + (n > 288))

    def test_second_placement_differs(self):
        self.assertNotEqual(self.c.balanced(152, 304, self.m), self.c.balanced(152, 304, self.m, True))

    def test_odd_count_rejected(self):
        with self.assertRaises(AssertionError):
            self.c.balanced(228, 304, self.m)


class Hooks(unittest.TestCase):
    def setUp(self):
        for m in ('hooks',):
            sys.modules.pop(m, None)
        self.p = mock.patch.dict(sys.modules, {'torch': mock.MagicMock()})
        self.p.start()
        self.h = importlib.import_module('hooks')

    def tearDown(self):
        self.p.stop()
        sys.modules.pop('hooks', None)

    def test_choices_are_scoped(self):
        h = self.h
        with h.use(8, {(1, 2): ('wv', 3)}, ('gqa', 1)):
            self.assertEqual(h.ACTIVE['proj'], {(1, 2): ('wv', 3)})
            with h.use(8):
                self.assertEqual((h.ACTIVE['proj'], h.ACTIVE['attn']), ({}, None))
            self.assertEqual(h.ACTIVE['attn'], ('gqa', 1))
        self.assertEqual(h.ACTIVE['attn'], None)

    def test_state_restored_after_error(self):
        with self.assertRaises(ValueError):
            with self.h.use(8, cus=4):
                raise ValueError
        self.assertIsNone(self.h.ACTIVE['cus'])

    def test_routing(self):
        h = self.h
        vllm = mock.MagicMock()
        mods = {k: vllm for k in ('vllm', 'vllm.model_executor', 'vllm.model_executor.layers', 'vllm.model_executor.layers.utils')}
        vllm.utils.rocm_unquantized_gemm_impl.return_value = 'stock'
        h.GEMM['x'] = lambda *a: ('custom', a[3])
        t = lambda b: types.SimpleNamespace(dim=lambda: 2, shape=(b, 4))
        W = types.SimpleNamespace(shape=(6, 4), data_ptr=lambda: 0)
        with mock.patch.dict(sys.modules, mods), h.use(8, {(4, 6): ('x', 7)}):
            self.assertEqual(h.linear_impl(t(8), W), ('custom', (7,)))
            self.assertEqual(h.linear_impl(t(9), W), 'stock')      # prefill or another batch never reaches the tuned kernel


class Energy(unittest.TestCase):
    def test_window(self):
        import energy
        ts = [i * 0.1 for i in range(101)]
        en = [int(i // 5 * 5 * 0.1 * 500 / (energy.UJ * 1e-6)) for i in range(101)]      # 500 W, accumulator updates every 0.5 s
        w = energy.window(ts, en, [500.0] * 101, 0, 10)
        assert abs(w[0] / w[3] - 500) < 1 and energy.judge(w, 0, 10) == 'ok'
        assert energy.judge(w, 0, 4) == 'short' and energy.judge(None, 0, 10) == 'no samples'
        assert energy.judge(energy.window(ts, en, [300.0] * 101, 0, 10), 0, 10) == 'disagree'


if __name__ == '__main__':
    unittest.main()
