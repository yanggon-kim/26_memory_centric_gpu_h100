"""Unsubmitted eager consumer binding candidate; requires actual decoder proof.

Derived from the qualified resident per-step context binding. No constructor,
job submission, GPU import, numerical acceptance or serving metric is provided.
"""
from contextlib import contextmanager


@contextmanager
def bind(engine, torch, green, stream, allocation, stream_proof, emit_range=None):
    """Bind every engine.step; preserve original returns and restore on failure.

    emit_range may be a context manager for a separately profiled pilot only.
    This wrapper reports host/stream admission, never actual kernel placement.
    """
    primary=torch.cuda.current_stream();original=engine.step
    state=dict(calls=0,stream_checks=[],actual_decoder_placement_verified=False,
               performance_qualified=False,clean_decoder_GPU_step_ms=None)
    assert allocation['actual_sm_count']>0
    assert allocation['green_context_id'] is not None if green is not None else allocation['green_context_id'] is None
    def check():
        proof=stream_proof(torch.cuda.current_stream())
        assert proof['green_context_id']==allocation['green_context_id']
        assert proof['actual_sm_count']==allocation['actual_sm_count']
        state['stream_checks'].append(proof)
    def step():
        index=state['calls'];state['calls']+=1
        pushed=False
        try:
            if green is not None:green.set_context();pushed=True
            torch.cuda.set_stream(stream)
            check()
            if emit_range is None:return original()
            with emit_range(index):return original()
        finally:
            # Restore the caller stream as well as its CUDA context on each
            # step. Native asynchronous transfer threads retain their own state.
            if pushed:green.pop_context()
            torch.cuda.set_stream(primary)
    engine.step=step
    try:yield state
    finally:
        if engine.step is step:engine.step=original
        else:raise RuntimeError('foreign engine.step replacement retained')
