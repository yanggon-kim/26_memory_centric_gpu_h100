"""Independently verify the own-device smoke/HF-to-NCU stopped-group barrier."""
import datetime as dt
from pathlib import Path
from physical_common import load,sha,JOB,NUM

def validate(barrier,expected,session,captures):
    assert barrier['status']=='verified_own_smoke_and_oracle_groups_stopped'
    assert barrier['protocol']=='independent_compiler_repair_prefill4096_v1' and barrier['qualification'] is False
    assert barrier['job_id']==JOB and barrier['numerical_identity']==NUM
    assert barrier['gpu_uuid']==session['gpu_uuid'] and barrier['context']==session['prefill_context']
    rows=barrier['processes'];assert len(rows)==len(expected)
    assert len({r['path'] for r in rows})==len(rows) and {r['path'] for r in rows}==set(expected)
    when=barrier['observed_unix_ns'];assert type(when) is int and when>0
    for row in rows:
        record,digest=expected[row['path']]
        assert row['sha256']==digest and row['status']==record['status']=='complete'
        assert row['pid']==record['pid'] and type(row['pid']) is int and row['pid']>1
        assert record['source_freeze_identity']==NUM and record['allocation_verification']['job_id']==JOB
        started=int(dt.datetime.fromisoformat(record['started_utc']).timestamp()*1e9)
        assert started+int(record['elapsed_s']*1e9)<=when
    assert captures and when<min(int(dt.datetime.fromisoformat(r['started_utc']).timestamp()*1e9) for r in captures)
    return True

def check(ctx,captures):
    root=ctx['root'];prefix='P4a_prefill_c'+str(ctx['session']['prefill_context'])+'_smoke'
    paths=[root/'results/processes'/(label+'.json') for label in ('inventory',prefix,prefix+'_hf')]
    expected={str(p):(load(p),sha(p)) for p in paths}
    return validate(load(root/'results/profiler_startup_barrier.json'),expected,ctx['session'],captures)
