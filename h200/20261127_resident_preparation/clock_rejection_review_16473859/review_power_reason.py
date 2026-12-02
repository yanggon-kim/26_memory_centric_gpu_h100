"""Decode recorded NVML reason bits; read-only access to the sealed pilot."""
import ast
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
PILOT=REPO/'h200/20261202_job16473859_continuation_windows_c32704_pilot'
BINDING=Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/lib/python3.10/site-packages/pynvml.py')

def main():
    inputs={}
    def read(path):
        raw=path.read_bytes();inputs[str(path)]=hashlib.sha256(raw).hexdigest();return raw.decode()
    tree=ast.parse(read(BINDING));values={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
            for target in node.targets:
                if isinstance(target,ast.Name):values[target.id]=node.value.value
    key='nvmlClocksThrottleReasonSwPowerCap';bit=values[key];assert bit==4
    guard=read(PILOT/'environment/controller_sources/thermal_guard.py')
    assert 'nvmlDeviceGetCurrentClocksThrottleReasons' in guard
    run=json.loads(read(PILOT/'runs/window_c32704_a0_control_before_t3/run.json'))
    samples=[json.loads(line) for line in read(PILOT/'environment/thermal_guard/samples.jsonl').splitlines()]
    rows=[]
    for i,trial in enumerate(run['cases'][0]['trials']):
        lo,hi=trial['wall_start_unix_ns'],trial['wall_end_unix_ns']
        interior=[s for s in samples if lo<=s['unix_ns']<=hi]
        assert interior
        counts=collections.Counter(str(s['clock_event_reasons']) for s in interior)
        rows.append(dict(trial=i,timed_guard_samples=len(interior),reason_counts=dict(counts),
                         software_power_cap_samples=sum(bool(s['clock_event_reasons'] & bit) for s in interior),
                         thermal_active_samples=sum(bool(s['thermal_active']) for s in interior)))
    assert len(rows)==3 and all(row['software_power_cap_samples']>0 for row in rows)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
    result=dict(status='software_power_cap_bit_recorded_in_each_timed_trial',constant={key:bit},trials=rows,input_sha256=inputs,
                scope='NVML reported software power capping during each rejected timed trial. This does not establish causation for every clock minimum, validate timing, or authorize system setting changes.')
    (ROOT/'results/power_reason_decode.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'}))

if __name__=='__main__':main()
