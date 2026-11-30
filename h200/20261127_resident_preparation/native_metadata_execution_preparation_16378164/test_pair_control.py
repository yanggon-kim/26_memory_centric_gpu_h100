"""CPU transformation tests against preserved real intrusive evidence."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
sys.path.insert(0,str(HERE.parent/'native_metadata_mode_preparation_16374593/candidate'))
spec=importlib.util.spec_from_file_location('metadata_campaign_candidate',HERE/'candidate/native_metadata_campaign.py')
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
from native_actor_inputs import validate
from native_metadata_certificate import validate as certificate_gate
from h200_priority_campaign import sha


class PairControl(unittest.TestCase):
    def test_real_retained_pair_transforms_without_rebinding_reference(self):
        core=REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct'
        source=core/'finite/pair/finite_pair.json';before=source.read_bytes();original=json.loads(before)
        certificate=HERE/'results/R24_manifest_bound_regression_v2.json'
        pair=candidate.pair_control(original,certificate,sha(certificate),
            dict(functional_pair=source,capture=Path('/tmp/CPU_fixture_not_created')),[32111,32112],'CPU_new_pair')
        session=json.loads((core/'finite/pair/producer/session.json').read_text())
        inputs=validate(pair,session,'producer',session['gpu_uuid'],original['job_id'],original['hostname'])
        gate=certificate_gate(pair,session,inputs)
        self.assertFalse(gate['GPU_metadata_mode_validated'])
        self.assertFalse(gate['performance_qualified'])
        self.assertFalse(pair['payload_proof'])
        self.assertTrue(original['payload_proof'])
        self.assertNotEqual(pair['requests'][0]['id'],original['requests'][0]['id'])
        for old,new in zip(original['requests'],pair['requests']):
            self.assertEqual({k:v for k,v in old.items() if k!='id'},{k:v for k,v in new.items() if k!='id'})
        self.assertEqual(source.read_bytes(),before)

    def test_identical_ports_rejected(self):
        with self.assertRaises(AssertionError):candidate.pair_control(
            dict(payload_proof=True),'certificate','sha',{},[123,123],'prefix')


if __name__=='__main__':unittest.main()
