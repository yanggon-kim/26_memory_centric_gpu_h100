import copy
import unittest
from h200_serving_trace import make_trace,trial_seed,summarize
from test_h200_review_serving_pilot import fixture
from verify_trace import verify_trace


class TraceChecks(unittest.TestCase):
    def fixture(self,pilot=False):
        phase='functional' if pilot else 'judging';seed=trial_seed(1,2,'development' if pilot else phase)
        trace=make_trace(seed,100.,12,phase)
        manifest=dict(pilot=pilot,acquisition=1,rate=100.,request_count=12,context=4,slo=dict(ttft_s=5.,maximum_inter_token_s=.1))
        row=dict(phase=phase,trial=2,policy='whole_separate',trace_seed=seed,trace_sha256=trace['sha256'],status='finite_trace_exact_outputs_and_composition_passed')
        data=fixture();data.update(trace=trace,status=row['status'],clean_serving_qualified=False,primary_J_per_token=None,slo=manifest['slo'])
        data['requests']={};data['scheduler_rows']=[];data['policy_rows']=[];data['steps']=[]
        for i,arrival in enumerate(trace['offered_s']):
            one=fixture();request=one['requests']['external0'];rid='internal'+str(i)
            request['offered_s']=arrival;request['admitted_s']+=arrival
            request['token_observed_s']=[t+arrival for t in request['token_observed_s']]
            request['first_token_s']=request['token_observed_s'][0];request['finished_s']=request['token_observed_s'][-1]
            request['internal_request_id']=rid;data['requests']['external'+str(i)]=request
            for r in one['scheduler_rows']:r['requests'][0]['request_id']=rid
            for key in ('scheduler_rows','policy_rows','steps'):data[key].extend(one[key])
        data['summary']=summarize(data['requests'],4.,manifest['slo'])
        sources={'h200_serving_policy.py':'a'*64,'h200_scheduler_observer.py':'b'*64}
        return manifest,row,data,sources

    def test_pilot_and_judging_have_exact_distinct_seed_protocols(self):
        for pilot in (False,True):
            m,r,d,s=self.fixture(pilot);result=verify_trace(m,r,d,list(range(64)),s)
            self.assertEqual(result['request_accounting']['offered_requests'],12)
            self.assertEqual(len(result['instrumented_engine_step_event_ms']['decode_only']),12*63)
            self.assertFalse(result['clean_timing_qualified'])

    def test_changed_seed_arrival_output_source_or_denominator_fails(self):
        for kind in ('seed','arrival','output','source','denominator','step'):
            with self.subTest(kind=kind):
                m,r,d,s=self.fixture()
                if kind=='seed':r['trace_seed']+=1
                elif kind=='arrival':next(iter(d['requests'].values()))['offered_s']+=.1
                elif kind=='output':next(iter(d['requests'].values()))['output_ids'][0]=-1
                elif kind=='source':s['h200_serving_policy.py']='c'*64
                elif kind=='denominator':d['summary']['offered_requests']=11
                else:d['steps'][1]['composition']='prefill_only'
                with self.assertRaises(AssertionError):verify_trace(m,r,d,list(range(64)),s)

    def test_lost_request_is_not_excluded_from_offered_denominator(self):
        m,r,d,s=self.fixture();d['requests'].pop(next(iter(d['requests'])))
        with self.assertRaises(AssertionError):verify_trace(m,r,d,list(range(64)),s)


if __name__=='__main__':unittest.main()
