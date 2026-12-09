"""Bounded optimized-engine startup diagnostics; never clean timing evidence."""
import argparse
import faulthandler
import json
from pathlib import Path
import runpy
import sys
import time

ENTRIES = ('controlled_vllm_experiments.py', 'h200_model_prefill_clock.py',
           'h200_prefill_budget_replay.py', 'h200_prefill_budget4096_replay.py')


def emit(stage, **values):
    print(json.dumps(dict(startup_diagnostic='optimized_engine_startup_v1',
        stage=stage, unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
        classification='instrumented startup diagnostic, not clean timing', **values)), flush=True)


def instrument(cls, timer, record=emit):
    original = cls.__init__

    def initialize(self, *args, **kwargs):
        record('llm_init_enter')
        try:
            result = original(self, *args, **kwargs)
            record('llm_init_return')
            return result
        except BaseException as error:
            record('llm_init_error', error=repr(error))
            raise
        finally:
            # Never put timer output inside a conditioning-to-target window.
            timer.cancel_dump_traceback_later()

    cls.__init__ = initialize

    def restore():
        cls.__init__ = original
        timer.cancel_dump_traceback_later()

    return restore


def main(args, forwarded):
    assert args.entry in ENTRIES and args.traceback_interval_s == 60
    entry = Path(__file__).resolve().with_name(args.entry)
    assert entry.is_file()
    faulthandler.enable(all_threads=True)
    faulthandler.dump_traceback_later(args.traceback_interval_s, repeat=True)
    emit('wrapper_started', entry=args.entry)
    restore = None
    previous = sys.argv
    try:
        emit('before_vllm_class_import')
        import vllm
        cls = vllm.LLM
        emit('vllm_class_import_complete')
        restore = instrument(cls, faulthandler)
        sys.argv = [str(entry), *forwarded]
        runpy.run_path(str(entry), run_name='__main__')
        emit('entry_complete')
    finally:
        if restore is not None:
            restore()
        else:
            faulthandler.cancel_dump_traceback_later()
        sys.argv = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry', required=True, choices=ENTRIES)
    parser.add_argument('--traceback-interval-s', type=int, default=60, choices=(60,))
    args, rest = parser.parse_known_args()
    if rest[:1] == ['--']:
        rest = rest[1:]
    main(args, rest)
