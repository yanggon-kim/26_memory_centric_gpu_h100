import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from h200_native_pd_contract import request_id
from native_actor_inputs import MODEL,REVISION,CONFIG,validate


def put(path,value):
    path.write_text(json.dumps(value)+'\n');return hashlib.sha256(path.read_bytes()).hexdigest()


class ActorInputs(unittest.TestCase):
    def fixture(self,root):
        session=dict(slurm_job_id='123',expected_hostname='node',gpu_uuid='GPU-a',frozen_source_identity='frozen')
        component=root/'component.json';digest=put(component,dict(status='known_data_transport_functional_review_passed',job_id='123',gpu_uuids=['GPU-a','GPU-b']))
        pair=dict(protocol='native_distinct_finite_functional_v1',job_id='123',hostname='node',host='127.0.0.1',request_prefix='pilot',roles={'producer':dict(gpu_uuid='GPU-a',port=20001),'consumer':dict(gpu_uuid='GPU-b',port=20002)},component_review=str(component),component_review_sha256=digest,requests=[])
        for index in range(2):
            expected=list(range(100+index*100,164+index*100))
            case=dict(batch_size=1,context_length=2,generated_tokens=64,prompt_ids=[[index+1,index+8]],output_digests_identical=True,warmup_output_ids=[[expected] for _ in range(3)],trials=[dict(output_ids=[expected],prefill_barrier={'passed':True},decode_iterations=63) for _ in range(3)])
            reference=dict(status='complete',cases=[case],config=dict(model_id=MODEL,model_revision=REVISION,config_sha256=CONFIG,seed=20261013,precision='BF16'),engine_settings=dict(dtype='bfloat16',max_model_len=128,tensor_parallel_size=1,pipeline_parallel_size=1),versions=dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0'))
            ref=root/f'ref{index}.json';sha=put(ref,reference)
            hf=root/f'hf{index}.json';hfsha=put(hf,dict(status='passed',dynamic_cache_gate_passed=True,static_cache_gate=dict(status='passed',passed=True),source_sha256=sha))
            ses=root/f'session{index}.json';sessha=put(ses,session)
            pair['requests'].append(dict(id=request_id('pilot_'+str(index),'127.0.0.1',20001,'127.0.0.1',20002),offered_s=index*.1,reference_run=str(ref),reference_run_sha256=sha,HF_reference=str(hf),HF_reference_sha256=hfsha,reference_session=str(ses),reference_session_sha256=sessha))
        return pair,session

    def change_reference(self,row,modify):
        path=Path(row['reference_run']);data=json.loads(path.read_text());modify(data);row['reference_run_sha256']=put(path,data)
        hfpath=Path(row['HF_reference']);hf=json.loads(hfpath.read_text());hf['source_sha256']=row['reference_run_sha256'];row['HF_reference_sha256']=put(hfpath,hf)

    def test_complete_distinct_hashed_reference_inputs_return_no_performance_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            pair,session=self.fixture(Path(folder));result=validate(pair,session,'producer','GPU-a','123','node')
            self.assertEqual(len(result['requests']),2);self.assertNotEqual(result['requests'][0]['prompt_token_ids'],result['requests'][1]['prompt_token_ids'])
            self.assertFalse(result['performance_qualified']);self.assertEqual(result['engine_settings']['dtype'],'bfloat16')

    def test_static_cache_failure_is_rejected_even_with_correct_file_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            pair,session=self.fixture(Path(folder));row=pair['requests'][0];path=Path(row['HF_reference']);value=json.loads(path.read_text());value['static_cache_gate']['passed']=False;row['HF_reference_sha256']=put(path,value)
            with self.assertRaises(AssertionError):validate(pair,session,'producer','GPU-a','123','node')

    def test_old_allocation_or_wrong_source_identity_never_transfers_reference_qualification(self):
        for field,value in [('slurm_job_id','old'),('frozen_source_identity','other')]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as folder:
                pair,session=self.fixture(Path(folder));row=pair['requests'][0];path=Path(row['reference_session']);data=json.loads(path.read_text());data[field]=value;row['reference_session_sha256']=put(path,data)
                with self.assertRaises(AssertionError):validate(pair,session,'producer','GPU-a','123','node')

    def test_actor_settings_mismatch_and_identical_prompt_controls_are_rejected(self):
        for mode in ('settings','identical'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                pair,session=self.fixture(Path(folder))
                def modify(data):
                    if mode=='settings':data['engine_settings']['max_model_len']=256
                    else:data['cases'][0]['prompt_ids']=[[1,8]]
                self.change_reference(pair['requests'][1],modify)
                with self.assertRaises(AssertionError):validate(pair,session,'producer','GPU-a','123','node')


if __name__=='__main__':unittest.main(verbosity=2)
