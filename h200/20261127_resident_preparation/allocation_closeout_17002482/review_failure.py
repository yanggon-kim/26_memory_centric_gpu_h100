"""Terminal R47 failure audit; successful worker gates stay strict."""
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
reviewer=module('r47_eager_reader',PREP/'eager_terminal_review_preparation_16951498/review_arm.py')
contracts=reviewer.contracts
sha,load=contracts.sha,contracts.load
archive=module('r47_failure_archive',PREP/'allocation_closeout_16473859/review.py')
sealer=module('r47_failure_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py')
closed=module('r47_failure_publishers',PREP/'eager_owner_recovery_preparation_16951498/recover_owner.py')

def audit(accounting):
    parent=REPO/'h200/20261212_job17002482_native_functional_c4096_eagerref_finite_eager_workers'
    owner=REPO/'h200/20261212_job17002482_eager_owner'
    proofs=load(HERE/'results/terminal_unit_archives.json')
    for row in proofs:
        proof,_=sealer.seal((REPO/row['root']).resolve(),archive)
        assert proof==row
    inputs=reviewer.retained.Inputs()
    decl_path=PREP/'eager_launch_preparation_16951498/candidate/results/activation.json'
    declaration=inputs.read(decl_path)
    files={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    private_root=decl_path.parent.parent
    private={str(p.relative_to(private_root)):sha(p) for p in private_root.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
    identity=contracts.source_contract(declaration,files,private)
    preserved=inputs.read(PREP/'source_epoch_preservation_be6e_17002482/results/preservation.json')
    assert preserved['numerical_identity']==identity and preserved['numerical_files']==342 and preserved['private_files']==3
    for record in preserved['records']:
        assert sha(PREP/'source_epoch_preservation_be6e_17002482'/record['preserved'])==record['sha256']
    owner_state=inputs.read(owner/'results/outcome.json')
    assert owner_state['status']=='partial_or_failed' and owner_state['numerical_identity']==identity
    records,publisher_hashes,receipts=closed.collect_closed(owner,inputs.read(owner/'results/publication_journal.json'))
    assert len(records)==5 and all(r['returncode']==0 for r in receipts)
    bundle=Path(owner_state['publication_evidence'])
    evidence=inputs.checked(bundle/'results/evidence.json',owner_state['publication_evidence_sha256'])
    assert evidence['records']==owner_state['closed_publisher_roots']==records[:4]
    assert owner_state['final_publication_root']==records[4]['root']
    for row in evidence['files']:
        assert sha(bundle/row['copy'])==sha(row['original'])==row['sha256']
    pair=inputs.read(parent/'eager_worker_stock/pair/finite_pair.json')
    cutoff=inputs.read(parent/'environment/slurm.json')['cutoff_unix_s']
    references=[]
    for request in pair['requests']:
        session,data,proof=reviewer.reference(request,parent,files,'17002482',cutoff,inputs)
        references.append(proof)
    preflight=reviewer.reference_preflight(parent,pair,files,inputs)
    failed=[]
    for role in ('producer','consumer'):
        base=parent/'eager_worker_stock/pair'/role
        session=inputs.read(base/'session.json')
        process=inputs.read(base/'results/processes/native_distinct_finite.json')
        log=base/'logs/native_distinct_finite.log';text=inputs.data(log).decode()
        assert 'FileNotFoundError' in text and '/runs/finite/.run.json.' in text
        assert 'No reports were generated' in text
        assert not (base/'runs/finite/run.json').exists()
        assert not list((base/'profiles').glob('*.nsys-rep'))
        assert not (base/'results/eager_worker_export.json').exists()
        assert session['slurm_job_id']=='17002482' and process['source_freeze_identity']==identity
        monitor_proof=None
        if role=='producer':
            assert process['status']=='rejected' and process['exit_code']==1
            assert process['monitor']['failure']=='synchronized actor completion boundary missing'
            assert sha(log)==process['log_sha256']
            pub=process['monitor']['publication'];mp=Path(process['monitor']['source'])
            assert pub['status']=='closed_writer_bytes_verified' and pub['writer_stopped_before_copy'] is True
            assert mp.stat().st_size==pub['bytes']>0 and sha(mp)==pub['sha256']
            monitor_proof=dict(path=str(mp),sha256=pub['sha256'],bytes=pub['bytes'],positive_actor_completion=False)
        else:
            assert 'exit_code' not in process and 'monitor' not in process
        failed.append(dict(role=role,process=str(base/'results/processes/native_distinct_finite.json'),
            process_sha256=sha(base/'results/processes/native_distinct_finite.json'),log_sha256=sha(log),
            supervisor_status=process.get('status','unfinished_initial_receipt'),closed_monitor=monitor_proof,
            actual_actor_or_model_capture_qualified=False))
    dispatch=inputs.read(parent/'results/eager_worker_dispatch.json')
    assert dispatch['status']=='partial_or_failed_eager_worker_controls'
    assert [(r['arm'],r['status']) for r in dispatch['arms']]==[
        ('stock','partial_or_failed'),('green132','pending'),('green112','pending')]
    inputs.unchanged()
    assert all(sha(path)==digest for path,digest in publisher_hashes.items())
    result=dict(status='terminal_failure_and_reference_evidence_reviewed_no_worker_qualification',
        accounting=accounting,numerical_identity=identity,strict_unit_archive_count=len(proofs),
        reference_proofs=references,preflight=preflight,failed_actors=failed,
        source_input_sha256=inputs.hashes,reviewer_sha256=sha(__file__),
        actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,
        serving_qualified=False,primary_energy_qualified=False,
        reference_transfer_to_future_allocation_permitted=False,
        limitation='Consumer supervisor receipt unfinished; no closed consumer monitor/drain claim. Both actor/model captures absent. Full64 references valid only in original source/job/UUID scope.',
        next_action='Seal failure audit and closeout; safe ff-only pull; activate tested output-directory repair with new exact source identity; submit one sequential two-H200 continuation.')
    with (HERE/'results/failure_review.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ['status','strict_unit_archive_count','numerical_identity']}))

if __name__=='__main__':contracts.terminal_before_read('17002482',audit)
