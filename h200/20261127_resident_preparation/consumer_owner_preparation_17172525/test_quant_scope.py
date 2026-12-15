"""Synthetic CPU statistics fixtures are never GPU measurement evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(HERE/'candidate'))

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

Q=module('consumer_quant_draft',HERE/'candidate/h200_consumer_post_prompt_quant.py')
R=module('consumer_quant_reader_draft',HERE/'candidate/h200_consumer_post_prompt_quant_review.py')
C=R.scope_contract

class Statistics:
    """Record the hierarchy supplied to the existing estimator, without inference."""
    @staticmethod
    def paired_ratio(numerator,denominator,draws):
        assert len(numerator)==len(denominator)==3
        assert all(len(v)==10 for v in numerator+denominator)
        return {'CPU_fixture_only':True,'ratio':1.05}
    @staticmethod
    def hierarchical_interval(values,draws):
        assert len(values)==3 and all(len(v)==10 for v in values)
        return {'CPU_fixture_only':True}

def rows():
    result=[]
    for a in range(3):
        for i,(label,arm,condition) in enumerate(Q.phases('decoder_full_vs_restricted')):
            for role in ('producer','consumer'):
                value=21. if label=='restricted' else 20.
                clock=dict(passed=role=='consumer',clocks={
                    'sm_clock_mhz':dict(minimum=1980 if role=='consumer' else 1320,maximum=1980),
                    'memory_clock_mhz':dict(minimum=3201,maximum=3201)})
                result.append(dict(acquisition=a,label=label,arm=arm,condition=condition,role=role,
                    gpu_uuid='GPU-'+role,source_identity='CPU-fixture-epoch',reference_signature='CPU-fixture-reference',
                    process_identity=[len(result)+100,1000+len(result)],hardware_signature=dict(sm_count=132,l2_bytes=60*1024**2,power_limit_w=700),
                    clock=clock,post_transfer_scope_passed=True,
                    phase_start_unix_ns=1000000000000+a*1000000000+i*200000000,
                    phase_end_unix_ns=1000000000000+a*1000000000+i*200000000+100000000,
                    metrics=dict(by_document={str(d):dict(post_prompt_decode_calls_host_ms=[[value]*62 for _ in range(10)],prefill_first_call_host_ms=[700.]*10) for d in (0,1)})))
    return result

class QuantitativeScope(unittest.TestCase):
    def analyze(self,data=None):return R.analyze(data if data is not None else rows(),[],'decoder_full_vs_restricted',Statistics,draws=10)

    def test_exact3acquisition_brackets_and_no_producer_question(self):
        cases=Q.fixed_cases('decoder_full_vs_restricted')
        self.assertEqual(len(cases),9)
        for a in range(3):self.assertEqual([c['label'] for c in cases if c['acquisition']==a],['full_before','restricted','full_after'])
        for target in (Q,R):
            with self.assertRaises(AssertionError):target.phases('producer_connector_penalty')

    def test_consumer_component_statistics_keep_joint_failure_and_final_gates(self):
        result=self.analyze()
        self.assertTrue(result['source_clock_trial_structure_passed'])
        self.assertTrue(result['consumer_clock_gate'])
        self.assertFalse(result['original_joint_clock_gate'])
        self.assertFalse(result['original_joint_rejection_changed'])
        for key in ['performance_qualified','clean_timing_qualified','actual_decoder_kernel_restriction_qualified','serving_qualified']:
            self.assertFalse(result[key])
        self.assertEqual(result['pilot_samples_in_estimator'],0)
        self.assertTrue(result['by_document']['0']['unadmitted_ratio']['CPU_fixture_only'])

    def test_consumer_clock_and_transfer_failure_block_estimation(self):
        for change in [lambda d:d[-1]['clock'].update(passed=False),lambda d:d[-1].update(post_transfer_scope_passed=False),
                       lambda d:d[-1]['clock']['clocks']['sm_clock_mhz'].update(minimum=1000)]:
            data=rows();change(data);result=self.analyze(data)
            self.assertFalse(result['source_clock_trial_structure_passed'])
            self.assertIsNone(result['by_document']['0']['unadmitted_ratio'])

    def test_missing_trials_and_calls_or_acquisition_block_estimation(self):
        for change in [lambda d:d.pop(),lambda d:d[-1]['metrics']['by_document']['0']['post_prompt_decode_calls_host_ms'].pop(),
                       lambda d:d[-1]['metrics']['by_document']['0']['post_prompt_decode_calls_host_ms'][0].pop()]:
            data=rows();change(data);self.assertFalse(self.analyze(data)['source_clock_trial_structure_passed'])

    def test_full_control_drift_blocks_estimation(self):
        data=rows()
        for row in data:
            if row['label']=='full_after' and row['role']=='consumer':
                row['metrics']['by_document']['0']['post_prompt_decode_calls_host_ms']=[[22.]*62 for _ in range(10)]
        result=self.analyze(data);self.assertFalse(result['drift_gate']);self.assertFalse(result['source_clock_trial_structure_passed'])

    def test_source_pair_process_identity_and_overlap_gates_retained(self):
        for change in [lambda d:d[-1].update(source_identity='foreign'),lambda d:d[-1].update(reference_signature='foreign'),
                       lambda d:d[-1].update(gpu_uuid='GPU-producer'),lambda d:d[-1].update(process_identity=d[-3]['process_identity']),
                       lambda d:d[0].update(phase_end_unix_ns=d[-1]['phase_end_unix_ns']+1)]:
            data=rows();change(data);self.assertFalse(self.analyze(data)['source_clock_trial_structure_passed'])

    def test_historical_joint_pilot_cannot_bypass_prospective_runtime_gate(self):
        old=json.loads((HERE.parent/'reader_repair_17093091/results/corrected_pilot_review.json').read_text())
        with self.assertRaises(AssertionError):Q.runtime_admission(old,'decoder_full_vs_restricted',{}, {})

class EpochGuards(unittest.TestCase):
    def fixture(self,mode='comparison'):
        names=Q.ACTOR_FILES[-5:]
        self.assertEqual(len(names),5)
        files={'scripts/'+name:hashlib.sha256((HERE/'candidate'/name).read_bytes()).hexdigest() for name in names}
        identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
        if mode=='comparison':
            phases=[dict(arm=arm,acquisition=a,selected_requests=[{}]*20,mode=mode,
                first_request_submit_unix_ns=100+a*100+i,job_id='CPU-fixture-job',source_identity=identity)
                for a in range(3) for i,(_,arm,_) in enumerate(Q.phases('decoder_full_vs_restricted'))]
        else:
            phases=[dict(arm=arm,acquisition=0,selected_requests=[{}]*6,mode=mode,
                first_request_submit_unix_ns=100+i,job_id='CPU-fixture-job',source_identity=identity) for i,arm in enumerate(['green132','green112'])]
        prospective=dict(protocol=C.PROTOCOL,status='declared_before_model_launch',created_unix_ns=1,
            job_id='CPU-fixture-job',numerical_identity=identity,declaration=C.DECLARATION,
            extra_source_sha256={name:files['scripts/'+name] for name in names})
        return prospective,files,phases,mode

    def test_both_prospective_epoch_shapes_accept_only_as_scope_checks(self):
        for mode in ['pilot','comparison']:self.assertEqual(C.prospective_epoch_gate(*self.fixture(mode)),C.PROTOCOL)

    def test_late_declaration_wrong_job_source_or_unregistered_file_rejected(self):
        for change in [lambda p,f,r:p.update(created_unix_ns=1000),lambda p,f,r:p.update(job_id='foreign'),
                       lambda p,f,r:p.update(numerical_identity='foreign'),lambda p,f,r:p['extra_source_sha256'].pop(next(iter(p['extra_source_sha256'])))]:
            p,f,r,mode=self.fixture();change(p,f,r)
            with self.assertRaises(AssertionError):C.prospective_epoch_gate(p,f,r,mode)

    def test_partial_acquisition_or_trial_shape_rejected(self):
        for change in [lambda r:r.pop(),lambda r:r[-1]['selected_requests'].pop(),lambda r:r[-1].update(acquisition=0)]:
            p,f,r,mode=self.fixture();change(r)
            with self.assertRaises(AssertionError):C.prospective_epoch_gate(p,f,r,mode)

if __name__=='__main__':unittest.main(verbosity=2)
