import copy
from types import SimpleNamespace
import unittest
from native_offered_loop import capture
from test_native_offered_loop import Clock,Channel


class ContractEngine:
    def __init__(self,role,clock,requests):
        self.role=role;self.clock=clock;self.requests={r['id']:r for r in requests};self.active={};self.admissions=[]
    def has_unfinished_requests(self):return bool(self.active)
    def add_request(self,rid,prompt,sampling):
        row=self.requests[rid];tokens=row['prompt_token_ids']+([] if self.role=='producer' else row['expected_output_ids'][:1])
        assert prompt['prompt_token_ids']==tokens
        assert sampling==(1 if self.role=='producer' else len(row['expected_output_ids'])-1)
        self.active[rid]=[];self.admissions.append(rid);return rid
    def step(self):
        self.clock.sleep(.001);output=[]
        for rid,ids in reversed(list(self.active.items())):
            wanted=self.requests[rid]['expected_output_ids'];wanted=wanted[:1] if self.role=='producer' else wanted[1:]
            ids.append(wanted[len(ids)]);done=len(ids)==len(wanted)
            output.append(SimpleNamespace(request_id=rid,outputs=[SimpleNamespace(token_ids=list(ids),finish_reason='length' if done else None)],finished=done))
            if done:del self.active[rid]
        return output


class DistinctContracts(unittest.TestCase):
    def requests(self):return [dict(id='a',offered_s=0.,prompt_token_ids=[11,12],expected_output_ids=list(range(100,164))),dict(id='b',offered_s=0.,prompt_token_ids=[21,22,23,24],expected_output_ids=list(range(200,712)))]

    def test_distinct_inputs_outputs_and_512_tokens_are_preserved_per_request(self):
        requests=self.requests();before=copy.deepcopy(requests);clock=Clock();channel=Channel()
        producer=ContractEngine('producer',clock,requests)
        capture('producer',producer,requests,None,None,lambda n:n,channel,1_000_000_000,1.,lambda value:None,clock)
        consumer=ContractEngine('consumer',clock,requests)
        result=capture('consumer',consumer,requests,None,None,lambda n:n,channel,1_000_000_000,1.,lambda value:None,clock)
        self.assertEqual(result['completed_count'],2);self.assertEqual(requests,before)
        for row in requests:
            actual=result['requests'][row['id']];self.assertEqual(actual['output_ids'],row['expected_output_ids'])
            self.assertEqual(len(actual['inter_token_s']),len(row['expected_output_ids'])-1)
            self.assertEqual(actual['prompt_tokens'],len(row['prompt_token_ids']))
        self.assertNotEqual(result['requests']['a']['input_reference_sha256'],result['requests']['b']['input_reference_sha256'])
        self.assertEqual(len(result['requests']['b']['output_ids']),512)
        self.assertFalse(result['transfer_drain_verified']);self.assertFalse(result['quantitative_qualified'])

    def test_another_requests_first_token_is_retained_and_rejected(self):
        requests=self.requests();clock=Clock();channel=Channel();saved=[]
        channel.first['a']=dict(request_id='a',token_id=requests[1]['expected_output_ids'][0],visible_s=0.)
        engine=ContractEngine('consumer',clock,requests)
        with self.assertRaises(AssertionError):capture('consumer',engine,requests,None,None,lambda n:n,channel,1_000_000_000,1.,lambda value:saved.append(copy.deepcopy(value)),clock)
        self.assertEqual(saved[-1]['offered_count'],2);self.assertEqual(saved[-1]['completed_count'],0)
        self.assertEqual(saved[-1]['requests']['a']['producer_first']['token_id'],200);self.assertEqual(engine.admissions,[])

    def test_missing_request_reference_never_silently_uses_common_fallback(self):
        requests=self.requests();del requests[1]['expected_output_ids'];clock=Clock();engine=ContractEngine('producer',clock,requests)
        with self.assertRaisesRegex(AssertionError,'complete input/reference contract'):
            capture('producer',engine,requests,[7],list(range(64)),lambda n:n,Channel(),1_000_000_000,1.,lambda value:None,clock)
        self.assertEqual(engine.admissions,[])


if __name__=='__main__':unittest.main(verbosity=2)
