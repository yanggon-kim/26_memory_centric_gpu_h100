import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from native_metadata_certificate import validate,PROTOCOL

REPO=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from native_actor_inputs import validate as input_validation


class Certificate(unittest.TestCase):
    def fixture(self):
        core=REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct'
        original=core/'finite/pair/finite_pair.json'
        pair=json.loads(original.read_text())
        certificate=REPO/'h200/20261127_resident_preparation/native_finite_review_preparation_16374593/results/external_review.json'
        pair.update(payload_proof=False,metadata_control_protocol=PROTOCOL,
                    functional_pair=str(original),functional_external_review=str(certificate),
                    functional_external_review_sha256=hashlib.sha256(certificate.read_bytes()).hexdigest())
        session=json.loads((original.parent/'producer/session.json').read_text())
        inputs=input_validation(pair,session,'producer',session['gpu_uuid'],pair['job_id'],pair['hostname'])
        return pair,session,inputs

    def test_actual_completed_functional_evidence_admits_only_CPU_prerequisite(self):
        result=validate(*self.fixture())
        self.assertFalse(result['GPU_metadata_mode_validated'])
        self.assertFalse(result['performance_qualified']);self.assertIsNone(result['clean_decoder_GPU_step_ms'])
        self.assertEqual(set(result['expected_native_transport_by_role']),{'producer','consumer'})

    def test_another_source_pair_or_job_cannot_borrow_the_completed_proof(self):
        for mode in ('source','device','job','outputs','settings','hash'):
            with self.subTest(mode=mode):
                pair,session,inputs=self.fixture()
                if mode=='source':session['frozen_source_identity']='another-source'
                if mode=='device':pair['roles']['consumer']['gpu_uuid']='GPU-another'
                if mode=='job':session['slurm_job_id']='another-job'
                if mode=='outputs':inputs['requests'][0]['expected_output_ids'][1]+=1
                if mode=='settings':inputs['engine_settings']['max_model_len']-=1
                if mode=='hash':pair['functional_external_review_sha256']='0'*64
                with self.assertRaises(AssertionError):validate(pair,session,inputs)


if __name__=='__main__':unittest.main(verbosity=2)
