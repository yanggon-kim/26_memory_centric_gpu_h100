"""CPU state/identity tests; toy engines do not prove native GPU execution."""
import copy
from types import SimpleNamespace
import unittest
from native_offered_loop import capture


class Clock:
    def __init__(self):self.ns=1_000_000_000
    def monotonic_ns(self):return self.ns
    def sleep(self,seconds):self.ns+=round(seconds*1e9)


class Channel:
    def __init__(self):self.first={};self.complete={}
    def put_first(self,rid,value):
        assert rid not in self.first;self.first[rid]=value
    def ready(self,rid):return self.first.get(rid)
    def put_complete(self,rid,value):
        assert rid not in self.complete;self.complete[rid]=value


class Engine:
    def __init__(self,clock):self.clock=clock;self.active={};self.admissions=[];self.widths=[];self.wrong=False;self.lose=False
    def has_unfinished_requests(self):return bool(self.active)
    def add_request(self,rid,prompt,sampling):
        assert rid not in self.active;self.active[rid]=[[],sampling]
        self.admissions.append((rid,list(prompt['prompt_token_ids']),sampling));return rid
    def step(self):
        self.clock.sleep(.001);self.widths.append(len(self.active));outputs=[]
        for rid,(ids,count) in reversed(list(self.active.items())):
            ids.append((0 if count==1 else len(ids)+1)+(999 if self.wrong else 0))
            done=len(ids)==count
            outputs.append(SimpleNamespace(request_id=rid,outputs=[SimpleNamespace(token_ids=list(ids),finish_reason='length' if done else None)],finished=done))
            if done or self.lose:del self.active[rid]
        return outputs


class Loop(unittest.TestCase):
    def run_capture(self,role,engine,channel,clock,requests=None,saved=None,timeout=1.):
        if requests is None:requests=[dict(id='a',offered_s=0.),dict(id='b',offered_s=0.),dict(id='c',offered_s=.004)]
        saved=[] if saved is None else saved
        return capture(role,engine,requests,[7]*4,list(range(64)),lambda count:count,channel,
            1_000_000_000,timeout,lambda ledger:saved.append(copy.deepcopy(ledger)),clock)

    def test_multiple_request_outputs_map_by_identity_in_reverse_order(self):
        clock=Clock();channel=Channel();producer=Engine(clock)
        produced=self.run_capture('producer',producer,channel,clock)
        self.assertGreaterEqual(max(producer.widths),2)
        self.assertEqual(produced['completed_count'],3)
        consumer=Engine(clock);result=self.run_capture('consumer',consumer,channel,clock)
        self.assertGreaterEqual(max(consumer.widths),3)
        self.assertEqual(result['completed_count'],3)
        for rid,row in result['requests'].items():
            self.assertEqual(row['output_ids'],list(range(64)))
            self.assertEqual(len(row['inter_token_s']),63)
            self.assertEqual(row['token_observed_s'][0],channel.first[rid]['visible_s'])
        self.assertEqual(len(channel.complete),3)
        self.assertFalse(result['transfer_drain_verified']);self.assertFalse(result['quantitative_qualified'])

    def test_arrivals_do_not_move_to_fit_busy_engine_or_handoff(self):
        clock=Clock();channel=Channel();engine=Engine(clock)
        result=self.run_capture('producer',engine,channel,clock)
        self.assertEqual([r['offered_s'] for r in result['requests'].values()],[0.,0.,.004])
        self.assertGreaterEqual(result['requests']['c']['admitted_s'],.004)
        self.assertEqual(channel.first['c']['visible_s'],result['requests']['c']['token_observed_s'][0])

    def test_wrong_outputs_are_retained_before_failure(self):
        clock=Clock();channel=Channel();engine=Engine(clock);engine.wrong=True;saved=[]
        with self.assertRaisesRegex(AssertionError,'greedy output'):
            self.run_capture('producer',engine,channel,clock,saved=saved)
        final=saved[-1];self.assertEqual(final['offered_count'],3)
        self.assertTrue(any(r.get('last_backend_output_ids')==[999] for r in final['requests'].values()))
        self.assertEqual(final['status'],'partial_or_failed');self.assertEqual(channel.first,{})

    def test_missing_handoff_preserves_all_offered_requests_at_deadline(self):
        clock=Clock();channel=Channel();engine=Engine(clock);saved=[]
        with self.assertRaises(TimeoutError):self.run_capture('consumer',engine,channel,clock,saved=saved,timeout=.01)
        self.assertEqual(saved[-1]['offered_count'],3);self.assertEqual(saved[-1]['completed_count'],0)
        self.assertEqual(saved[-1]['unfinished_ids'],['a','b','c'])

    def test_wrong_identity_or_future_handoff_never_admits_consumer(self):
        for bad in (dict(request_id='other',token_id=0,visible_s=0.),dict(request_id='a',token_id=0,visible_s=100.)):
            with self.subTest(bad=bad):
                clock=Clock();channel=Channel();channel.first['a']=bad;engine=Engine(clock);saved=[]
                with self.assertRaises(AssertionError):self.run_capture('consumer',engine,channel,clock,saved=saved)
                self.assertEqual(engine.admissions,[]);self.assertEqual(saved[-1]['requests']['a']['producer_first'],bad)

    def test_lost_admitted_request_is_rejected_without_shrinking_denominator(self):
        clock=Clock();channel=Channel()
        for rid in ('a','b','c'):channel.first[rid]=dict(request_id=rid,token_id=0,visible_s=0.)
        engine=Engine(clock);engine.lose=True;saved=[]
        # c is offered later; a/b are deliberately lost after one output.
        requests=[dict(id=rid,offered_s=0.) for rid in ('a','b','c')]
        with self.assertRaisesRegex(AssertionError,'lost admitted'):
            self.run_capture('consumer',engine,channel,clock,requests=requests,saved=saved)
        self.assertEqual(saved[-1]['offered_count'],3);self.assertEqual(saved[-1]['completed_count'],0)


if __name__=='__main__':unittest.main()
