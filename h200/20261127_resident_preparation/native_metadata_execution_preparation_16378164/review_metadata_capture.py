"""Read-only external correctness review of a sealed metadata-only pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from review_capture import Inputs,actor


def review(root,core):
    from native_actor_inputs import validate
    from native_metadata_certificate import validate as certificate_gate
    from native_metadata_review import review as artifact_review
    root=root.resolve();core=core.resolve();inputs=Inputs()
    for sealed in (root,core):
        receipts=list((sealed/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
        receipt=inputs.read(receipts[0]);assert receipt['status']=='archive_transfer_verified'
        assert receipt['every_archive_member_verified']
    manifests=list((core/'gpu0/environment').glob('source_freeze_*.json'));assert len(manifests)==1
    manifest=inputs.read(manifests[0])
    assert hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()==manifest['identity']
    pair_path=root/'finite_pair.json';pair=inputs.read(pair_path)
    assert pair['payload_proof'] is False
    assert Path(pair['functional_pair']).resolve()==core/'finite/pair/finite_pair.json'
    certificate=inputs.checked(pair['functional_external_review'],pair['functional_external_review_sha256'])
    for path,digest in certificate['input_sha256'].items():
        assert hashlib.sha256(inputs.data(path)).hexdigest()==digest
    supervision=inputs.read(root/'results/finite_pair_supervision.json')
    assert supervision['pair_sha256']==inputs.hashes[str(pair_path)]
    runs={};descriptors={};admissions=[]
    for role in ('producer','consumer'):
        base=root/role
        session,run=actor(base,pair,inputs,manifest['files'])
        assert session['frozen_source_identity']==manifest['identity']
        descriptors[role]=validate(pair,session,role,session['gpu_uuid'],pair['job_id'],pair['hostname'])
        admissions.append(certificate_gate(pair,session,descriptors[role]))
        bound=supervision['roles'][role]
        assert inputs.hashes[str(base/'runs/finite/run.json')]==bound['run_sha256']
        assert inputs.hashes[str(base/'results/processes/native_distinct_finite.json')]==bound['process_sha256']
        runs[role]=run
    assert descriptors['producer']==descriptors['consumer'] and admissions[0]==admissions[1]
    reproduced=artifact_review(runs['producer'],runs['consumer'],descriptors['producer']['requests'],
        inputs.hashes[str(pair_path)],admissions[0])
    assert reproduced==inputs.read(root/'results/finite_pair_artifact_review.json')
    assert supervision['status']==reproduced['status']
    assert inputs.read(root/'results/outcome.json')['status']==reproduced['status']
    inputs.unchanged()
    return dict(status='external_metadata_functional_review_passed',job_id=pair['job_id'],
        source_identity=manifest['identity'],actual_supervised_GPU_capture_verified=True,
        artifact_review=reproduced,input_sha256=inputs.hashes,inputs_unchanged=True,
        performance_qualified=False,clean_decoder_GPU_step_ms=None,primary_J_per_token=None,
        scope='Metadata-only correctness, actual transfer, phase and owned-cleanup admission only. '
              'No clean timing, producer-penalty, capacity, goodput, intrusion, energy or restricted-worker acceptance.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','core','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation')
    assert all(not args.output.resolve().is_relative_to(p.resolve()) for p in (args.root,args.core))
    result=review(args.root,args.core)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k not in ('input_sha256','artifact_review')})
