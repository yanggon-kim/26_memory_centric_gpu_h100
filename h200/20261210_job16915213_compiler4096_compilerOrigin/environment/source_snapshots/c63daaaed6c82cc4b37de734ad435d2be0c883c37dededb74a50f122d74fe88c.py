"""Explicit producer cache-history treatment outside the host timing window.

No clock/power settings. Uses the existing fixed memory workload, with its
actual placement relabeled before producer admission rather than after prefill.
"""
import math
import time

CONFIG=dict(protocol='producer_prequeue_memory_v1',seconds=1.0,
            buffer_bytes=268435456,scope='producer_prequeue_only')


def validate(config):
    assert config==CONFIG,'conditioning treatment differs from declared fixed protocol'


def create(torch,config):
    validate(config)
    from decode_precondition import create as memory_workload
    workload=memory_workload(torch,dict(protocol='memory_settle_v3',seconds=1.0,
        buffer_bytes=268435456,scope='conditioned_decode_only'))
    def condition():
        start=time.time_ns();result=workload();end=time.time_ns()
        assert result['protocol']=='memory_settle_v3'
        result.update(protocol=CONFIG['protocol'],start_unix_ns=start,end_unix_ns=end,
            scope='Fixed private-buffer memory workload before producer/stock request admission; outside primary host timing and request raw-energy brackets. Changes cache history and offered TTFT; not a clock setting, decoder conditioning, deployed serving or energy result.')
        return result
    return condition


def receipt(config,row,role):
    if config is None:
        assert row.get('producer_prequeue_conditioning') is None
        return
    validate(config)
    sample=row.get('producer_prequeue_conditioning')
    if role=='consumer':
        assert sample is None,'consumer treatment must remain unchanged';return
    assert role in ('stock','producer') and sample is not None
    assert sample['protocol']==CONFIG['protocol'] and sample['buffer_bytes']==CONFIG['buffer_bytes']
    assert type(sample['copies']) is int and sample['copies']>0 and sample['copies']%32==0
    assert sample['copies']<=32768
    assert math.isfinite(sample['wall_ms']) and sample['wall_ms']>=1000
    assert math.isfinite(sample['gpu_event_ms']) and sample['gpu_event_ms']>0
    assert type(sample['start_unix_ns']) is int and type(sample['end_unix_ns']) is int
    assert sample['start_unix_ns']<sample['end_unix_ns']<=row['raw_energy_counter']['before']['query_start_unix_ns']<=row['submit_unix_ns']
    assert sample['scope'].startswith('Fixed private-buffer memory workload before producer/stock request admission;')
