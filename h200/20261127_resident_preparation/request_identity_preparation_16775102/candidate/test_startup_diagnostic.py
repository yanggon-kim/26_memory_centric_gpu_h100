"""CPU constructor forwarding and diagnostic lifecycle checks."""
from pathlib import Path
import sys
import unittest

REPO = next(p for p in Path(__file__).resolve().parents if (p / '.git').is_dir())
sys.path.insert(0, str(REPO / 'scripts'))
from h200_startup_diagnostic import instrument


class Timer:
    def __init__(self): self.cancellations = 0
    def cancel_dump_traceback_later(self): self.cancellations += 1


class Diagnostic(unittest.TestCase):
    def test_forwards_settings_and_restores_constructor(self):
        class Engine:
            def __init__(self, *args, **kwargs): self.actual = (args, kwargs)
        original = Engine.__init__; timer = Timer(); events = []
        restore = instrument(Engine, timer, lambda stage, **kw: events.append(stage))
        settings = dict(dtype='bfloat16', enforce_eager=False, seed=20261013)
        try:
            engine = Engine('pinned-model', **settings)
            self.assertEqual(engine.actual, (('pinned-model',), settings))
            self.assertEqual(events, ['llm_init_enter', 'llm_init_return'])
            self.assertEqual(timer.cancellations, 1)
        finally: restore()
        self.assertIs(Engine.__init__, original)

    def test_exception_remains_failure_and_cancels_timer(self):
        error = RuntimeError('constructor failure')
        class Engine:
            def __init__(self): raise error
        timer = Timer(); events = []; original = Engine.__init__
        restore = instrument(Engine, timer, lambda stage, **kw: events.append((stage, kw)))
        try:
            with self.assertRaises(RuntimeError) as caught: Engine()
            self.assertIs(caught.exception, error)
            self.assertEqual(events[-1], ('llm_init_error', {'error': repr(error)}))
            self.assertEqual(timer.cancellations, 1)
        finally: restore()
        self.assertIs(Engine.__init__, original)


if __name__ == '__main__': unittest.main(verbosity=2)
