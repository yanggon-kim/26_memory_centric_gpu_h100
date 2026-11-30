"""Synthetic metadata transforms of archived GPU artifacts; no new GPU proof."""
import copy
import json
from pathlib import Path
import sys
import unittest
import test_metadata_certificate as fixture
REPO=fixture.REPO
from native_metadata_certificate import validate
from native_metadata_review import review


class MetadataReview(unittest.TestCase):
    def fixture(self):
        pair,session,inputs=fixture.Certificate().fixture();admission=validate(pair,session,inputs)
        root=Path(pair['functional_pair']).parent
        values=[json.loads((root/role/'runs/finite/run.json').read_text()) for role in ('producer','consumer')]
        for value in values:
            value.update(payload_proof=False,metadata_only=True,pair_sha256='CPU-descriptor')
            for ledger in value['request_ledger']['requests'].values():
                ledger['payload_proof']=False;ledger['injected']=[]
                for direction in ('sent','received'):
                    for row in ledger[direction]:row.pop('sha256',None)
        return values,inputs['requests'],admission

    def call(self,values,requests,admission):return review(*values,requests,'CPU-descriptor',admission)

    def test_geometry_and_outputs_do_not_claim_payload_or_performance(self):
        values,requests,admission=self.fixture();result=self.call(values,requests,admission)
        self.assertEqual(result['status'],'metadata_artifact_checks_passed_external_gates_pending')
        self.assertFalse(result['performance_qualified']);self.assertFalse(result['GPU_metadata_mode_validated'])
        self.assertFalse(result['transfer_drain_qualified']);self.assertIsNone(result['clean_decoder_GPU_step_ms'])
        self.assertTrue(all(not row['injected_payload_proof_in_this_run'] for row in result['requests'].values()))

    def test_malformed_or_incomplete_artifacts_rejected(self):
        for mode in ('flattened','hash','injected','missing_layer','outputs','phase','callback','unfinished','transport','source','pool'):
            with self.subTest(mode=mode):
                values,requests,admission=self.fixture();p,c=values;rid=requests[0]['id']
                if mode=='flattened':
                    for v,direction in ((p,'sent'),(c,'received')):
                        row=v['request_ledger']['requests'][rid][direction][0];row['shape']=[row['nbytes']//2]
                if mode=='hash':p['request_ledger']['requests'][rid]['sent'][0]['sha256']='invented'
                if mode=='injected':c['request_ledger']['requests'][rid]['injected']=[{}]
                if mode=='missing_layer':c['request_ledger']['requests'][rid]['received'].pop()
                if mode=='outputs':c['client']['requests'][rid]['output_ids'][-1]+=1
                if mode=='phase':c['scheduler_rows'][0]['any_preempted_request']=True
                if mode=='callback':p['post_client']['send_observer']['callback_ids'].pop()
                if mode=='unfinished':c['client']['unfinished_ids']=[rid]
                if mode=='transport':c['effective_native_transport']={}
                if mode=='source':c['frozen_source_identity']='other'
                if mode=='pool':c['post_client']['native_buffers']['receive_store_entries']=1
                with self.assertRaises(AssertionError):self.call(values,requests,admission)


if __name__=='__main__':unittest.main(verbosity=2)
