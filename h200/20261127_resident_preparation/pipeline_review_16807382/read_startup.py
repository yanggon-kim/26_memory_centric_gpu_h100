"""Terminal-only R41 startup/serialization audit; never numerical qualification."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
JOB = '16807382'
NUM = '61338fe1a04fb5d034916b9b66f00cd2933992dd63d808b338d97e188b4c10bb'
TERMINAL = {'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}

def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def unix_ns(value): return int(dt.datetime.fromisoformat(value).timestamp()*1e9)

def cleanup(row, log):
    assert row['status'] in ('complete','failed','timeout','rejected')
    assert sha(log) == row['log_sha256'], 'final log differs from supervisor hash'
    assert row['source_freeze_identity'] == NUM
    assert row['allocation_verification']['job_id'] == JOB
    proof = row.get('process_group_cleanup')
    if row['status'] == 'timeout': assert proof, 'timeout lacks group cleanup'
    if proof:
        assert proof['pgid'] == row['pid']
        assert proof['cleanup_complete'] is True and proof['remaining_live_pids'] == []
        assert proof['launcher_returncode'] == row['exit_code']
    return dict(status=row['status'], log_sha256=sha(log), cleanup=proof)

def stages(text):
    records = []
    for line in text.splitlines():
        try: value = json.loads(line)
        except ValueError: continue
        if isinstance(value,dict) and value.get('startup_diagnostic') == 'optimized_engine_startup_v1':
            assert value['classification'] == 'instrumented startup diagnostic, not clean timing'
            assert type(value['unix_ns']) is int and type(value['monotonic_ns']) is int
            records.append(value)
    # App-range replay may launch multiple complete wrappers. Keep all attempts.
    return records

def barrier(data, release, first, model_rows, roles):
    assert data['status'] == 'verified_release_before_first_NCU'
    assert data['release'] == release
    assert release['status'] == 'released_after_numerical_groups_stopped'
    assert release['job_id'] == JOB and release['numerical_identity'] == NUM
    assert release['gpu_uuid'] == roles['model_clock'] != roles['prefill_budget']
    assert release['qualification'] is False
    assert release['checked_process_group_ids']
    assert set(release['checked_process_group_ids']) == {r['pid'] for r in model_rows}
    assert unix_ns(release['released_utc']) <= data['observed_unix_ns'] <= unix_ns(first['started_utc'])
    assert first['command'][first['command'].index('--gpu-uuid')+1] == roles['prefill_budget']
    return True

def case_roots(parent):
    result = [(kind, parent.with_name(parent.name+'_'+kind)/case) for kind,case in
              [('model_clock','model_phase'),('prefill_budget','c16384_chunk1024')]]
    assert all(root.is_dir() for _,root in result), 'both actual R41 case directories required'
    return result

def main(parent):
    # Refuse inspection/publication as a final audit before terminal accounting.
    raw = subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    rows = [r.split('|') for r in raw.splitlines() if r.strip()]
    assert {r[0] for r in rows} == {JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'} and len(rows)==4
    assert all(r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
    parent = parent.resolve()
    assert parent.parent == REPO/'h200' and parent.name.endswith('_job'+JOB+'_paired_pipeline')
    spec = importlib.util.spec_from_file_location('strict_archive',PREP/'allocation_closeout_16473859/review.py')
    reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
    evidence = {}
    def record(p): evidence[str(p.relative_to(REPO))] = sha(p); return load(p)
    roots = [parent, parent.with_name(parent.name+'_model_clock'), parent.with_name(parent.name+'_prefill_budget')]
    archives = [reader.verify_archive(p) for p in roots]
    admission = record(parent/'environment/admission.json')
    assert admission['job_id']==JOB and admission['numerical_source_identity']==NUM
    roles = admission['uuid_roles']; assert len(set(roles.values()))==2
    result = {}; model_rows = []; captures = []
    for kind, root in case_roots(parent):
        checked = []
        for path in sorted((root/'results/processes').glob('*.json')):
            row = record(path)
            if not row.get('pid'): continue
            log = root/row['log']; evidence[str(log.relative_to(REPO))]=sha(log)
            proof = cleanup(row,log)
            if kind=='model_clock': model_rows.append(row)
            command = row['command']
            if any(Path(c).name=='h200_startup_diagnostic.py' for c in command):
                entry = command[command.index('--entry')+1]
                assert entry == ('h200_model_prefill_clock.py' if kind=='model_clock' else 'h200_prefill_budget_replay.py')
                proof['startup_stages'] = stages(log.read_text(errors='replace'))
                proof['startup_evidence_present'] = bool(proof['startup_stages'])
                if kind=='prefill_budget': captures.append(row)
            checked.append(dict(label=row['label'],**proof))
        assert checked, 'actual process receipts required for each case'
        result[kind]=checked
    verified_barrier = False
    if captures:
        physical = roots[2]/'c16384_chunk1024/results/profiler_startup_barrier.json'
        model = roots[1]/'model_phase/results/model_startup_release.json'
        b,r = record(physical),record(model)
        assert Path(b['release_path']).resolve()==model
        assert b['release_sha256']==sha(model)
        first = min(captures,key=lambda r:unix_ns(r['started_utc']))
        verified_barrier = barrier(b,r,first,model_rows,roles)
    assert all(sha(REPO/p)==digest for p,digest in evidence.items())
    out = dict(status='terminal_startup_protocol_audited',job_id=JOB,numerical_identity=NUM,
        accounting=rows,archives=archives,cases=result,serialized_NCU_launch_verified=verified_barrier,
        evidence_sha256=evidence,performance_qualified=False,serving_qualified=False,
        physical_traffic_qualified=False,primary_J_per_token=None,
        scope='Startup stages, final log hashes and timeout cleanup receipts only. Numerical/HF/NCU/clock gates require separate review.',
        reviewer_sha256=sha(Path(__file__)),reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    with (HERE/'results/startup_audit.json').open('x') as f: json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=out['status'],serialized_NCU_launch_verified=verified_barrier)))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent',type=Path,required=True)
    main(parser.parse_args().parent)
