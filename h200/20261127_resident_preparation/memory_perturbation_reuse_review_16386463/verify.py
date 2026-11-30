"""Reproduce read-only retained J6 profile/source/run integrity checks."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())


def main():
    record=json.loads((ROOT/'results/review.json').read_text())
    for name,digest in record['input_sha256'].items():
        assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==digest,name
    cohort=REPO/'h200/20261019_job14182525'
    sources=set()
    for name in record['legacy_profile_checks']:
        profile=json.loads((REPO/name).read_text())
        assert profile['status']=='complete' and profile['exact_reference_ids']
        assert profile['clock_qualification']['passed'] and len(profile['step_ms'])==10
        allocation=profile['allocation_proof'];a,b=allocation['observed_smids']
        assert allocation['disjoint_api_resources'] and not set(a)&set(b)
        assert len(a)==allocation['decoder']['actual_sm_count']==104
        assert len(b)==allocation['competitor']['actual_sm_count']==28
        assert allocation['parent_sm_count']==132
        assert allocation['decoder']['green_context_id']!=allocation['competitor']['green_context_id']
        run_path=cohort/profile['run_source'];sources.add(str(run_path))
        run=json.loads(run_path.read_text());case=run['cases'][0]
        assert len(case['trials'])==10 and len(case['warmup_output_ids'])==3
        pilot=json.loads((cohort/profile['concurrency_pilot']).read_text())
        assert pilot['status']=='complete' and pilot['both_contexts_observed'] and pilot['exact_reference_ids']
    assert len(sources)==15 and record['qualified_legacy_contrasts']==4
    assert not record['current32B_qualified'] and not record['current_GPU_execution']
    print(json.dumps(dict(status='retained_original_scope_inputs_and_profile_checks_reproduced',runs=len(sources),legacy_contrasts=4,current32B_qualified=False)))


if __name__=='__main__':main()
