"""Bind the observer reader once to an actually submitted job; no run writes."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent


def main(job):
    assert job.isdigit()
    submission=json.loads((PREP/'compiler_serialization16K_preparation_16891958/candidate/results/submission.json').read_text())
    assert submission['status']=='submitted' and submission['job_id']==job
    path=HERE/'physical_common.py';source=path.read_text()
    assert "JOB='UNASSIGNED'" in source and submission['numerical_identity'] in source
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    source=source.replace("JOB='UNASSIGNED'","JOB="+repr(job))
    path.write_text(source)
    result=dict(status='observer_bound_to_actual_submission',job_id=job,
        numerical_identity=submission['numerical_identity'],GPU_execution=False,run_metadata_modified=False,
        previous_common_sha256=before,common_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    with (HERE/'results/job_binding.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],job_id=job)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job-id',required=True)
    main(parser.parse_args().job_id)
