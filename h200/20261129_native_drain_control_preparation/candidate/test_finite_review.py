import copy
import hashlib
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from native_finite_review import review


class PairReview(unittest.TestCase):
    def fixture(self,generated_tokens=3):
        requests=[dict(id='a',offered_s=0.,prompt_token_ids=[1,2],expected_output_ids=[3,4,5]),
                  dict(id='b',offered_s=.1,prompt_token_ids=[8,9,10],expected_output_ids=[6,7,8])]
        for index,row in enumerate(requests):row['expected_output_ids']=list(range(20+index*1000,20+index*1000+generated_tokens))
        values={}
        identifiers=[]
        for role in ('producer','consumer'):
            rows={};clients={}
            for request in requests:
                rid=request['id'];sent=[]
                for layer in range(64):
                    identifier=rid+'#model.layers.'+str(layer)+'.self_attn'
                    sent.append(dict(tensor_id=identifier,layer_index=layer,dtype='torch.bfloat16',
                        contiguous=True,nbytes=65536,shape=[1,2,16,8,128],
                        sha256=hashlib.sha256(identifier.encode()).hexdigest()))
                    if role=='producer':identifiers.append(identifier)
                rows[rid]=dict(sent=sent if role=='producer' else [],
                    received=copy.deepcopy(sent) if role=='consumer' else [],
                    injected=[dict(row,injected=True,completed=True) for row in sent] if role=='consumer' else [],
                    native_receive_completions=[row['tensor_id'] for row in sent] if role=='consumer' else [])
                first=request['offered_s']+.5
                clients[rid]=dict(status='complete',offered_s=request['offered_s'],
                    output_ids=request['expected_output_ids'][:1] if role=='producer' else request['expected_output_ids'],
                    token_observed_s=[first] if role=='producer' else [first+i*.1 for i in range(generated_tokens)])
            schedule=[]
            for step in range(1 if role=='producer' else generated_tokens-1):
                queries=[]
                for request in requests:
                    context=len(request['prompt_token_ids'])
                    queries.append(dict(request_id=request['id'],computed_tokens_before_step=0 if role=='producer' else context+step,
                        original_prompt_tokens=context if role=='producer' else context+1,
                        scheduled_input_queries=context if role=='producer' else 1,
                        prompt_input_queries=context if role=='producer' else int(step==0),
                        post_prompt_input_queries=0 if role=='producer' else int(step>0)))
                schedule.append(dict(requests=queries,any_preempted_request=False))
            values[role]=dict(role=role,pair_sha256='a'*64,gpu_uuid='GPU-'+role,frozen_source_identity='source',versions={'test':'CPU'},
                status='functional_capture_complete_pair_review_pending',
                client=dict(completed_count=2,offered_count=2,unfinished_ids=[],requests=clients),
                post_client=dict(status='post_client_host_conditions_observed_GPU_validation_pending',
                    native_buffers=dict(receive_store_entries=0,allocated_host_tensor_blocks=0)),
                request_ledger=dict(observer_errors=[],in_flight_API_calls=0,requests=rows),scheduler_rows=schedule)
        values['producer']['post_client']['send_observer']=dict(mechanical_send_conditions_satisfied=True,
            errors=[],successful_return_ids=identifiers,callback_ids=identifiers,expected_tensor_ids=identifiers)
        return values['producer'],values['consumer'],requests

    def test_concurrent_routing_and_phase_checks_never_admit_performance(self):
        for count in (3,64,512):
            with self.subTest(generated_tokens=count):
                producer,consumer,requests=self.fixture(count);result=review(producer,consumer,requests,'a'*64)
                self.assertEqual(len(result['requests']),2);self.assertFalse(result['performance_qualified'])
                self.assertFalse(result['transfer_drain_qualified']);self.assertIsNone(result['clean_decoder_GPU_step_ms'])

    def test_cross_request_payload_is_rejected(self):
        producer,consumer,requests=self.fixture()
        consumer['request_ledger']['requests']['a']['injected'][0]['sha256']=consumer['request_ledger']['requests']['b']['injected'][0]['sha256']
        with self.assertRaises(AssertionError):review(producer,consumer,requests,'a'*64)

    def test_recomputed_prompt_and_global_preemption_are_rejected(self):
        for mode in ('recompute','preempt'):
            with self.subTest(mode=mode),self.assertRaises(AssertionError):
                producer,consumer,requests=self.fixture()
                if mode=='recompute':consumer['scheduler_rows'][0]['requests'][0]['computed_tokens_before_step']=0
                else:consumer['scheduler_rows'][0]['any_preempted_request']=True
                review(producer,consumer,requests,'a'*64)

    def test_partial_offered_denominator_is_not_complete(self):
        producer,consumer,requests=self.fixture();consumer['client']['completed_count']=1
        with self.assertRaises(AssertionError):review(producer,consumer,requests,'a'*64)


if __name__=='__main__':unittest.main(verbosity=2)
