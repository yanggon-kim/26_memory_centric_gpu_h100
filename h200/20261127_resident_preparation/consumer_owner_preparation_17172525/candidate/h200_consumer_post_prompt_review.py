"""Future source-registered consumer-scope pilot review; never performance admission."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import consumer_post_prompt_contract as contract

BASE_PIN='7d5e1be3ebec8bbc9c7608eb1a2decd9eed792208a59f88a84848870809e252c'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reference_device(source,hf,pair,inputs,original_request,reference,proof):
    for key,target in [('reference_run','source'),('HF_reference','HF_reference')]:
        assert original_request[key]==reference[target]
        assert original_request[key+'_sha256']==reference[target+'_sha256']
    session=inputs.read(original_request['reference_session'],original_request['reference_session_sha256'])
    assert session['slurm_job_id']==pair['job_id']==proof['job_id']
    assert session['expected_hostname']==pair['hostname']==proof['hostname']
    assert session['frozen_source_identity']==proof['numerical_identity']
    assert session['gpu_uuid'] in proof['allocated_GPU_UUIDs']
    assert source['hardware']['uuid']==hf['gpu_uuid']==session['gpu_uuid']
    return True

def build(base_path):
    """Preserve the original artifact predicates and its documented UUID correction."""
    base_path=Path(base_path);data=base_path.read_bytes();assert sha(base_path)==BASE_PIN
    spec=importlib.util.spec_from_file_location('consumer_scope_preserved_reader',base_path)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    tree=ast.parse(data)
    function,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='functional_inputs']
    wanted=ast.parse("assert source['hardware']['uuid']==hf['gpu_uuid']==pair['roles']['producer']['gpu_uuid']").body[0]
    replacements=0
    for node in function.body:
        if not isinstance(node,ast.For):continue
        for i,statement in enumerate(node.body):
            if ast.dump(statement,include_attributes=False)==ast.dump(wanted,include_attributes=False):
                node.body[i]=ast.parse("assert _reference_device(source,hf,pair,inputs,original['requests'][i],reference,proof)").body[0]
                replacements+=1
    assert replacements==1
    reader.__dict__['_reference_device']=reference_device
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(Path(__file__)), 'exec'),reader.__dict__)
    return reader

def review(root,repository):
    root=Path(root).resolve();repository=Path(repository).resolve()
    reader=build(repository/'scripts/h200_review_eager_worker_host.py')
    original=reader.review(root/'pilot')
    assert original['capture_complete_and_correct'] and original['errors']==[]
    inputs=reader.Inputs()
    prospective=inputs.read(root/'environment/consumer_scope.json')
    admission=inputs.read(root/'pilot/environment/admission.json')
    files=admission['source']['numerical_files']
    assert prospective['numerical_identity']==admission['source']['numerical_identity']
    for name,digest in prospective['extra_source_sha256'].items():
        inputs.checked(repository/'scripts'/name,digest)
        assert files['scripts/'+name]==digest
    inputs.checked(root/'environment/scope_controller_source.py',prospective['extra_source_sha256']['h200_consumer_post_prompt_campaign.py'])
    phases=[]
    for arm in ('green132','green112'):
        rows={r['role']:r for r in original['rows'] if r['arm']==arm and r['condition']=='native'}
        assert set(rows)=={'producer','consumer'}
        runs={role:inputs.read(row['run'],row['run_sha256']) for role,row in rows.items()}
        phases.append(contract.phase_gate(rows['producer'],rows['consumer'],runs['producer'],runs['consumer'],'pilot'))
    result=contract.prospective_runtime_admission(original,phases,prospective,files)
    inputs.unchanged()
    result.update(original_joint_pilot_review=original,phases=phases,
        input_sha256={**original['input_sha256'],**inputs.hashes},inputs_unchanged=True,
        reader_sha256=sha(__file__),reference_device_correction='Hash-bound original reference session UUID on the same allocated pair; original artifact/source/clock/output/process predicates retained.')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--repository',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(review(args.root,args.repository),indent=2))
