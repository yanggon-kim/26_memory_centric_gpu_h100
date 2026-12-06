"""Review R36's four retained physical captures without qualifying a contrast."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())

def interruption_gate(outcome, records, parent_state):
    assert parent_state=='PREEMPTED'
    children={r['kind']:r['exit_code'] for r in outcome['children']}
    assert children=={'competition':0,'prefill_traffic':-15}
    assert outcome['safe_to_archive'] is True
    keys=[(r['acquisition'],r['condition']) for r in records]
    assert len(keys)==4 and len(set(keys))==4
    assert set(keys)=={(a,c) for a in (0,1) for c in ('whole','chunk256')}
    assert all(r['passed'] and r['blocked'] is None for r in outcome['thermal_qualification'])

def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16698221',
        '-o','JobIDRaw,State,ExitCode'],text=True)
    spec=importlib.util.spec_from_file_location('R36_common',HERE/'pilot_prefill_reader.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    parent=reader.terminal_rows(raw)
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    assert all(r[1].split()[0].rstrip('+') in reader.TERMINAL for r in rows)
    root=REPO/'h200/20261206_job16698221_paired_pipeline_prefill_traffic/c32704'
    pipeline=root.parent;parent_root=REPO/'h200/20261206_job16698221_paired_pipeline'
    proof,inputs=reader.sealed_snapshot(pipeline)
    parent_proof,parent_inputs=reader.sealed_snapshot(parent_root);inputs.update(parent_inputs)
    outcome=reader.load(parent_root/'results/worker_outcome.json')
    recorded=reader.load(root/'results/prefill_traffic.json')
    interruption_gate(outcome,recorded['records'],parent[1])
    assert recorded['physical_comparison_complete'] is False
    declaration=reader.load(reader.PREP/'results/activation.json')
    actual={str(p.relative_to(REPO)):reader.digest(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    reader.verify_declaration(declaration,actual)
    assert len(declaration['orchestration_files'])==12
    assert all(reader.digest(reader.PREP/n)==v for n,v in declaration['orchestration_files'].items())
    session=reader.load(root/'session.json')
    assert session['slurm_job_id']=='16698221' and session['frozen_source_identity']==reader.NUM
    thermal_dir=parent_root/'environment/thermal_prefill_traffic'
    assert not reader.load(thermal_dir/'initial.json')['thermal_active']
    samples=[json.loads(l) for l in (thermal_dir/'samples.jsonl').read_text().splitlines()]
    assert samples and all(not s['thermal_active'] and s['gpu_uuid']==session['gpu_uuid'] for s in samples)
    assert not (thermal_dir/'blocked.json').exists()
    sys.path.insert(0,str(REPO/'scripts'))
    # Reuse every strict smoke/reference, source, process, prefix, NCU and replay
    # check from the complete-capture reader; its completeness result stays false.
    results,reference,complete,scope=reader.review_prefill(root,session,32704)
    assert complete is False and len(results)==4
    assert all(reader.digest(Path(p))==sha for p,sha in inputs.items())
    result=dict(status='four_retained_physical_captures_independently_reproduced',
        job_id='16698221',reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        terminal_parent=parent,numerical_source_identity=reader.NUM,gpu_uuid=session['gpu_uuid'],
        results=results,strict_reference=reference,verified_archive=proof,
        verified_parent_archive=parent_proof,input_sha256=inputs,original_inputs_unchanged=True,
        complete_physical_prefill_totals_reproduced=False,physical_comparison_qualified=False,
        ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None,
        scope=scope+' PREEMPTED at4of6 captures; two acquisitions only. No three-acquisition contrast or cross-UUID pooling.')
    target=HERE/'results/c32704_preempted.json'
    with target.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':result['status'],'retained_captures':len(results),'comparison_qualified':False}))

if __name__=='__main__':main()
