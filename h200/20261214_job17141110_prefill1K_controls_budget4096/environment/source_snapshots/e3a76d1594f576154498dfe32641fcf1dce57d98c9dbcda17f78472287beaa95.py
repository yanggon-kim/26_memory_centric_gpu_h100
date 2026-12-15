"""Exact-output and selected-range proof for every prefill profiler replay."""
from pathlib import Path
from h200_priority_campaign import load,sha,valid_tokens
from h200_review_functional_pilots import prefix_coverage


def qualify(base,expected_run,condition,gpu_uuid):
    assert condition in ('whole','chunk4096')
    base=Path(base);publications=sorted(base.glob('pass[0-9][0-9][0-9].json'))
    directories={p.name for p in base.glob('pass[0-9][0-9][0-9]') if p.is_dir()}
    published={p.stem for p in publications};proofs=[]
    expected=expected_run['cases'][0]
    assert expected['batch_size']==1 and expected['generated_tokens']==64
    assert expected['context_length'] in (1024,8192,16384,32704)
    for path in publications:
        proof={'publication':str(path),'publication_sha256':sha(path),'passed':False}
        try:
            publication=load(path);output=Path(publication['output'])
            assert publication['status']=='complete' and publication['profile_condition']==condition
            assert output.resolve()==(base/path.stem).resolve()
            manifest_path=output/'prefill_resident.json';manifest=load(manifest_path)
            assert manifest['status']=='complete' and manifest['profile_condition']==condition
            selected=publication.get('selected_condition_only',False)
            assert type(selected) is bool
            protocol='resident_prefill_budget4096_selected_v1' if selected else 'resident_prefill_budget4096_v1'
            assert manifest['protocol']==protocol and manifest.get('selected_condition_only',False)==selected
            if selected:
                assert manifest['condition_order']==[condition] and set(manifest['conditions'])=={condition}
                arm=manifest['conditions'][condition]
                assert arm['status']=='complete' and len(arm['warmups'])==len(arm['trials'])==3
                assert arm['budget']==(expected['context_length'] if condition=='whole' else 4096)
                assert arm['whole']==(condition=='whole')
            native_path=output/condition/'run.json';native=load(native_path)
            assert native['hardware']['uuid']==gpu_uuid and valid_tokens(native,expected['trials'][0]['output_ids'])
            if selected:assert native['prefill_protocol']['version']==protocol
            case=native['cases'][0]
            assert case['prompt_ids']==expected['prompt_ids'] and case['prompt_sha256']==expected['prompt_sha256']
            assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,expected['context_length'],64)
            assert all(native['config'][key]==expected_run['config'][key]
                for key in ('model_id','model_revision','precision','seed','generated_tokens'))
            interval_path=output/condition/'prefill_interval_output.json';interval=load(interval_path)
            assert interval['prefix']==condition+'_measured0'
            assert interval['prefill']==case['trials'][0]['prefill_and_first_token']
            prefix_coverage(interval['prefill'],expected['context_length'])
            assert interval['first_selected_ids']==[[row[0]] for row in expected['trials'][0]['output_ids']]
            proof.update(passed=True,native=str(native_path),native_sha256=sha(native_path),
                manifest=str(manifest_path),manifest_sha256=sha(manifest_path),
                selected_interval=str(interval_path),selected_interval_sha256=sha(interval_path))
        except (OSError,ValueError,KeyError,AssertionError) as error:proof['error']=str(error)
        proofs.append(proof)
    return {'passed':bool(proofs) and directories==published and all(p['passed'] for p in proofs),
        'passes':proofs,'unpublished_directories':sorted(directories-published),
        'missing_output_directories':sorted(published-directories),
        'scope':'Replay correctness/publication only; profiler counter coverage, units, source/isolation/clock and clean-timing joins remain separate. Replay passes are not independent acquisitions.'}
