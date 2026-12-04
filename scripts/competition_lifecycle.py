"""Explicit context restoration and competitor startup outside decode timing."""
from contextlib import contextmanager
import time


@contextmanager
def activate(device,context,torch,stream):
    previous_stream=torch.cuda.current_stream()
    previous_context=device.set_current(context)
    try:
        torch.cuda.set_stream(stream)
        yield
    finally:
        try:device.set_current(previous_context)
        finally:torch.cuda.set_stream(previous_stream)


def measured_trial(original,runner,engine,*args,clock=time,**kwargs):
    """Use the existing post-barrier/pre-timing hook; restore it on all paths."""
    existed=hasattr(engine,'_h200_predecode_condition')
    previous=getattr(engine,'_h200_predecode_condition',None)
    started=False
    def prepare():
        nonlocal started
        assert not started,'prefill barrier hook repeated'
        result=previous() if previous is not None else None
        runner.start();started=True
        return result
    engine._h200_predecode_condition=prepare
    result=None
    try:
        result=original(engine,*args,**kwargs)
        runner.primary_result=result
        assert started,'original producer did not reach its verified prefill barrier'
        return result
    finally:
        try:runner.stop()
        finally:
            if existed:engine._h200_predecode_condition=previous
            else:del engine._h200_predecode_condition
        if result is not None and started:
            assert runner.ready_unix_ns<=result['wall_start_unix_ns']
            assert runner.stop_requested_unix_ns>=result['wall_end_unix_ns']
            assert not runner.expired,'competitor deadline expired; no complete overlap treatment'
            result['competition_lifecycle']=dict(protocol='post_barrier_pre_timing_competitor_v3',
                ready_unix_ns=runner.ready_unix_ns,stop_requested_unix_ns=runner.stop_requested_unix_ns,
                startup_inside_primary_window=False,drain_inside_primary_window=False,
                scope='Owned startup after original prefill barrier/conditioning and before primary window; stop/drain after original primary completion. Actual per-tick placement/overlap/dose still require external proof.')


def enclosure_overlap(samples,start,end):
    """Necessary CPU-enclosure intersection only; not a GPU overlap proof."""
    assert type(start) is int and type(end) is int and start<end
    return sum(sample['start_unix_ns']<end and sample['end_unix_ns']>start for sample in samples)


@contextmanager
def activate_worker(device,context,torch,stream):
    """Initialize this dedicated worker thread before explicit context replacement.

    Device.set_current(ctx) pops a prior context. A fresh competitor thread must
    establish its primary context first. This is outside the decode window.
    Main-thread/nested decoder bindings continue using activate unchanged.
    """
    device.set_current()
    with activate(device,context,torch,stream):
        yield
