"""Owner-only provisional observations from an already sealed functional parent.

Read-only. No scheduler/GPU calls or original metadata writes. Rebuilds the
functional proof and requires archive/live-tree equality before assessing closed
module/context/exported-record observations. This never finalizes a nonterminal
Slurm parent's metadata or grants quantitative/trace/energy admission.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tarfile

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
PROTOCOL='owned_closed_eager_worker_observations_v1'
SEMANTIC='native_finite_eager_module_NVTX_v2_outer_forward'
LIBRARIES=(
 'outer_forward_review_preparation_17061439/review_arm.py',
 'outer_forward_review_preparation_17061439/contracts.py',
 'outer_forward_review_preparation_17061439/semantic_launches.py',
 'native_finite_review_preparation_16374593/review_capture.py',
 'eager_kernel_review_preparation_16951498/read_kernels.py',
 'outer_forward_launch_closure_preparation_17061439/launch_closure.py')


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
    return value.hexdigest()
def stream_sha(stream):
    value=hashlib.sha256()
    for block in iter(lambda:stream.read(8*1024**2),b''):value.update(block)
    return value.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def module(path):
    spec=importlib.util.spec_from_file_location('closed_owner_'+sha(path),path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class Inputs:
    def __init__(self):self.hashes={}
    def checked(self,path,digest=None):
        path=Path(path);assert path.is_absolute() and not path.is_symlink()
        actual=sha(path)
        if digest is not None:assert actual==digest,'input digest changed: '+str(path)
        if str(path) in self.hashes:assert self.hashes[str(path)]==actual,'input changed during owner review'
        self.hashes[str(path)]=actual;return path
    def read(self,path,digest=None):return load(self.checked(path,digest))
    def data(self,path):return self.checked(path).read_bytes()
    def unchanged(self):assert all(sha(path)==value for path,value in self.hashes.items()),'input changed during owner review'


def sealed_parent(root):
    """Same strict all-member and live-tree checks, with no receipt creation."""
    root=Path(root);assert not root.is_symlink();root=root.resolve();receipts=list((root/'results').glob('archive_transfer_*.json'))
    assert len(receipts)==1,'one verified closed parent archive required'
    receipt_path=receipts[0];receipt=load(receipt_path)
    assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified'] is True
    archive=Path(receipt['archive']);manifest_path=Path(receipt['source_manifest'])
    assert archive.is_absolute() and not archive.is_symlink()
    assert manifest_path.is_absolute() and manifest_path.is_relative_to(root) and not manifest_path.is_symlink()
    assert sha(archive)==receipt['archive_sha256'] and sha(manifest_path)==receipt['manifest_sha256']
    rows=load(manifest_path)['files'];expected={}
    for row in rows:
        path=root/row['path'];assert path.resolve().is_relative_to(root) and path.resolve()==path and not path.is_symlink()
        assert row['path'] not in expected and path not in (manifest_path,receipt_path)
        assert type(row['bytes']) is int and row['bytes']>=0
        expected[row['path']]=dict(bytes=row['bytes'],sha256=row['sha256'])
    archived={root.name+'/'+name:value for name,value in expected.items()}
    manifest_name=root.name+'/'+str(manifest_path.relative_to(root))
    archived[manifest_name]=dict(bytes=manifest_path.stat().st_size,sha256=sha(manifest_path))
    with tarfile.open(archive,'r:gz') as stream:
        members=stream.getmembers();assert len(members)==len(archived) and {m.name for m in members}==set(archived)
        for member in members:
            assert member.isfile() and member.size==archived[member.name]['bytes']
            with stream.extractfile(member) as content:assert stream_sha(content)==archived[member.name]['sha256']
    paths=list(root.rglob('*'));assert not any(path.is_symlink() for path in paths)
    actual={str(path.relative_to(root)):dict(bytes=path.stat().st_size,sha256=sha(path)) for path in paths if path.is_file()}
    expected[str(manifest_path.relative_to(root))]=dict(bytes=manifest_path.stat().st_size,sha256=sha(manifest_path))
    expected[str(receipt_path.relative_to(root))]=dict(bytes=receipt_path.stat().st_size,sha256=sha(receipt_path))
    assert actual==expected,'live input tree differs from verified archive'
    return dict(root=str(root),archive=str(archive),archive_sha256=receipt['archive_sha256'],
        manifest=str(manifest_path),manifest_sha256=receipt['manifest_sha256'],receipt=str(receipt_path),receipt_sha256=sha(receipt_path),
        every_member_verified=True,live_tree_matches_archive=True,members_verified=len(archived)),{str(root/name):row['sha256'] for name,row in actual.items()}


def source_admission(repository,files,identity,script):
    repository=Path(repository).resolve();script=Path(script).resolve()
    assert (repository/'.git').is_dir() and script==repository/'scripts/h200_closed_worker_admission.py'
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==identity
    assert files['scripts/h200_closed_worker_admission.py']==hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()
    assert all(sha(repository/name)==digest for name,digest in files.items()), 'canonical numerical source changed'
    return dict(numerical_identity=identity,implementation_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest())


def evaluate(profiles,arm):
    """Strict joint observations only; not absence of simultaneous record loss."""
    assert arm in ('stock','green132','green112') and set(profiles)=={'producer','consumer'}
    observations={}
    for role,profile in profiles.items():
        semantic=profile['semantic_launch_review'];closure=profile['exported_record_closure']
        module_ok=(semantic['protocol']==SEMANTIC and semantic['coverage']['all_expected_callbacks_observed'] is True
            and semantic['all_core_callbacks_have_launch_correlated_kernels'] is True
            and not semantic['profiler_diagnostics']['blocking_diagnostics'])
        gaps=any(profile[k] for k in ('unresolved_API_kernel_records','outside_capture_launch_rowids','foreign_kernel_globalPids'))
        if role=='consumer' and arm!='stock':
            worker=profile['worker_steps'];grant=132 if arm=='green132' else 112
            context=(worker['status']=='structural_worker_step_context_agreement'
                and worker['all_observed_worker_step_launches_expected_context'] is True
                and worker['requested_sm_count']==worker['granted_sm_count']==grant
                and type(worker['expected_green_context_id']) is int and worker['expected_green_context_id']>0
                and profile['captured_green_context_ids']==[worker['expected_green_context_id']])
        else:grant=132;context=(profile['all_observed_capture_kernels_full_context'] is True and profile['captured_green_context_ids']==[0])
        observed=bool(module_ok and not gaps and context and closure['passed'] is True and type(profile['correlated_kernel_count']) is int and profile['correlated_kernel_count']>0)
        observations[role]=dict(joint_module_launch_and_context_checks_observed=observed,
            required_sm_grant=grant,observed_sm_grant=(profile['worker_steps']['granted_sm_count'] if role=='consumer' and arm!='stock' else 132 if context else None),
            sm_grant_scope=('Reported Green-stream resource; capture context membership is checked separately.' if role=='consumer' and arm!='stock' else 'Full-device count only when all observed capture kernels use default context.'),
            callback_scope_complete=module_ok,context_observations_agree=bool(context),
            exported_record_bijection_observed=closure['passed'] is True,structural_gaps_present=bool(gaps),
            unmatched_model_range_kernel_rowids=semantic['launch_unmatched_kernel_rowids'])
    return dict(protocol=PROTOCOL,status='closed_worker_joint_observations_passed' if all(v['joint_module_launch_and_context_checks_observed'] for v in observations.values()) else 'closed_worker_joint_observations_rejected',
        bounded_clean_capture_observations_ready=all(v['joint_module_launch_and_context_checks_observed'] for v in observations.values()),
        arm=arm,observations=observations,actual_decoder_kernel_restriction_qualified=False,
        trace_completeness_qualified=False,clean_timing_qualified=False,performance_qualified=False,
        serving_qualified=False,primary_J_per_token=None,live_allocation_verified_by_this_reader=False,
        scope='Closed instrumented observations for an owner scheduling decision only. Exported API/kernel bijection cannot detect simultaneous loss of both records. Terminal/source/private/archive/semantic/intrusion assessment remains necessary for final comparison admission; no optimized restriction, clean time, goodput, physical traffic, energy or area conclusion.')


def inspect(repository,parent,proof_path,arm):
    repository=Path(repository).resolve();parent=Path(parent).resolve();proof_path=Path(proof_path).resolve()
    assert not proof_path.is_relative_to(parent), 'owner output proof must be outside sealed parent'
    assert parent.parent==repository/'h200' and arm in ('stock','green132','green112')
    inputs=Inputs();proof=inputs.read(proof_path);files=proof['numerical_files'];identity=proof['numerical_identity']
    source=source_admission(repository,files,identity,__file__)
    assert os.environ.get('SLURM_JOB_ID')==proof['job_id'] and socket.gethostname()==proof['hostname'], 'current owner environment required'
    assert proof['arm']==arm and proof['status']=='closed_finite_functional_launch_prerequisites_observed'
    case=parent/('eager_worker_'+arm)
    assert Path(proof['source_pair'])==case/'pair/finite_pair.json'
    archive,sealed=sealed_parent(parent)
    inputs.hashes.update(sealed)
    for name,digest in proof['input_sha256'].items():inputs.checked(name,digest)
    for name,digest in proof['dependency_sha256'].items():inputs.checked(name,digest)
    for name in ('closed_finite_proof.py','h200_connector_timeline.py','h200_scope_index.py','h200_native_semantic_ranges.py'):
        inputs.checked(repository/'scripts'/name,files['scripts/'+name])
    sys.path.insert(0,str(repository/'scripts'))
    builder=module(repository/'scripts/closed_finite_proof.py')
    assert builder.review(case,files,identity,proof['job_id'],proof['allocated_GPU_UUIDs'])==proof,'functional proof did not reproduce'
    prep=repository/'h200/20261127_resident_preparation'
    libraries={name:inputs.checked(prep/name) for name in LIBRARIES}
    contracts=module(libraries[LIBRARIES[0]])
    semantic_reader=module(libraries[LIBRARIES[2]])
    kernel_reader=module(libraries[LIBRARIES[4]])
    closure=module(libraries[LIBRARIES[5]])
    timeline_reader=module(repository/'scripts/h200_connector_timeline.py')
    pair=inputs.read(proof['source_pair'],proof['source_pair_sha256'])
    supervision=inputs.read(case/'pair/results/finite_pair_supervision.json')
    assert supervision['status']=='finite_pair_artifact_checks_passed_external_gates_pending'
    profiles={}
    for role in ('producer','consumer'):
        base=case/'pair'/role;session=inputs.read(base/'session.json');run=inputs.read(base/'runs/finite/run.json')
        export=contracts.export_contract(base,session,supervision['profiles'][role],inputs)
        gate=inputs.read(base/'runs/finite/eager_worker_capture_gate.json')
        process=inputs.read(base/'results/processes/native_distinct_finite.json')
        assert gate['actor_pid']==process['monitor']['completion_boundary']['actor_pid']
        timeline=timeline_reader.read(Path(export['database']),gate['actor_pid'],'eager_worker_client_and_drain:'+role)
        semantic=semantic_reader.read(base,session,pair,role,files,inputs,timeline,normalized_requests=proof['requests'])
        contexts=sorted({k.get('greenContextId') or 0 for k in timeline['selected_kernels']})
        profile=dict(semantic_launch_review=semantic,export=export,actor_pid=gate['actor_pid'],
            captured_green_context_ids=contexts,correlated_kernel_count=timeline['selected_launch_correlated_kernel_records'],
            unresolved_API_kernel_records=timeline['missing_or_ambiguous_API_kernel_records'],
            outside_capture_launch_rowids=timeline['outside_selected_launch_window_kernel_rowids'],
            foreign_kernel_globalPids=timeline['foreign_kernel_globalPids'])
        profile['exported_record_closure']=closure.read(Path(export['database']),gate['actor_pid'],'eager_worker_client_and_drain:'+role)
        if role=='consumer' and arm!='stock':
            green=inputs.read(base/'runs/finite/eager_decoder_green.json')
            assert green['gpu_uuid']==run['gpu_uuid'] and green['requested_sm_count']==pair['eager_decoder_allocation']['requested_sm_count']
            profile['worker_steps']=kernel_reader.read(Path(export['database']),gate['actor_pid'],run,green)
        else:profile['all_observed_capture_kernels_full_context']=(contexts==[0] and not profile['unresolved_API_kernel_records'] and not profile['outside_capture_launch_rowids'] and not profile['foreign_kernel_globalPids'])
        profiles[role]=profile
    result=evaluate(profiles,arm)
    inputs.unchanged()
    assert all(sha(repository/name)==digest for name,digest in files.items()), 'source changed during owner review'
    result.update(job_id=proof['job_id'],hostname=proof['hostname'],allocated_GPU_UUIDs=proof['allocated_GPU_UUIDs'],
        numerical_identity=identity,source=source,parent=str(parent),functional_proof=str(proof_path),functional_proof_sha256=sha(proof_path),
        archive=archive,profiles=profiles,input_sha256=inputs.hashes,inputs_unchanged=True,
        terminal_accounting_performed=False,requires_fresh_live_allocation_and_idle_checks_before_launch=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repository','parent','proof'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--arm',choices=('stock','green132','green112'),required=True)
    args=parser.parse_args();print(json.dumps(inspect(args.repository,args.parent,args.proof,args.arm),indent=2))
