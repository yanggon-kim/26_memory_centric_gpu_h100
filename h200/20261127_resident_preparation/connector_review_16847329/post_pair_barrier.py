"""Exact recorded post-pair process set and temporal ordering."""
import datetime as dt
from pathlib import Path
from contracts import JOB,NUM,load,sha

def unix_ns(value):
    return int(dt.datetime.fromisoformat(value).timestamp()*1e9)

def validate(wait,expected,roles,first_started_ns):
    assert wait['status']=='verified_post_connector_groups_stopped'
    assert wait['protocol']=='post_connector_serialized_prefill_v1'
    assert wait['job_id']==JOB and wait['numerical_identity']==NUM
    assert wait['qualification'] is False
    assert wait['preceding_pair_uuids']==[roles[v] for v in ('producer','consumer')] and len(set(roles.values()))==2
    assert expected and len(wait['processes'])==len(expected)
    paths=[v['path'] for v in wait['processes']]
    assert len(paths)==len(set(paths)) and set(paths)==set(expected)
    assert 0<wait['observed_unix_ns']<first_started_ns
    for row in wait['processes']:
        actual=expected[row['path']]
        assert row=={k:actual[k] for k in ('path','sha256','pid','status')}
        assert type(row['pid']) is int and row['pid']>1
        assert row['status'] in ('complete','failed','timeout','rejected')
        assert actual['job_id']==JOB and actual['source_identity']==NUM
        assert actual['finished_unix_ns']<=wait['observed_unix_ns']
    return True

def check(ctx,capture_rows):
    parent=ctx['parent']
    core=Path(ctx['session']['preceding_functional_root'])
    expected={}
    for cohort in (core,parent/'connector_semantic'):
        assert cohort.exists()
        for path in cohort.rglob('results/processes/*.json'):
            row=load(path)
            if not row.get('pid'):continue
            assert row['status'] in ('complete','failed','timeout','rejected')
            expected[str(path)]=dict(path=str(path),sha256=sha(path),pid=row['pid'],status=row['status'],
                job_id=row['allocation_verification']['job_id'],source_identity=row['source_freeze_identity'],
                finished_unix_ns=unix_ns(row['started_utc'])+int(row['elapsed_s']*1e9))
        for path in cohort.rglob('results/current_process.json'):assert load(path)['status']=='idle'
    assert capture_rows
    wait=load(ctx['root']/'results/profiler_startup_barrier.json')
    return validate(wait,expected,ctx['admission']['uuid_roles'],min(unix_ns(v['started_utc']) for v in capture_rows))
