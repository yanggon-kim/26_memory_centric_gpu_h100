"""CPU-only simulated records: no GPU measurement or provenance qualification."""
import copy
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_reader',HERE/'read_phase_data.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)


class IndependentContracts(unittest.TestCase):
    def fixture(self):
        expected=dict(gpu_uuid='GPU-owned',numerical_identity='c'*64,entry_sha256='b'*64,
                      native_sources={name:'a'*64 for name in ('shoreline_native.py','shoreline_kernels.py','shoreline_green.py')})
        hardware=dict(uuid='GPU-owned',name='NVIDIA H200 CPUfixture',compute_capability=[9,0],
                      sm_count=132,l2_bytes=60*1024**2,total_memory_bytes=140*1024**3,
                      driver='CPUfixture',power_limit_w=560)
        native=dict(status='complete',hardware=copy.deepcopy(hardware),policy=dict(warmups=3,trials=10,seed=20261013),
                    source_sha256=copy.deepcopy(expected['native_sources']),versions=dict(torch='2.11.0+cu130'),
                    cases=[dict(id='stream_512mib',correctness='passed',metadata=dict(pattern='stream',footprint_bytes=536870912),trials=[dict(gpu_event_ms=1)]*10)])
        def sensor(start,end):
            return dict(query_start_unix_ns=start,query_end_unix_ns=end,gpu_uuid='GPU-owned',
                        sm_clock_mhz=1200,memory_clock_mhz=3201,raw_power_mw=550000,
                        raw_power_limit_mw=560000,temperature_c=60,clock_event_reasons=4,thermal_active=False)
        captures=[]
        for acquisition in range(3):
            rows=[];samples=[]
            for arm in reader.ORDERS[acquisition]:
                for trial in range(6):
                    start=10**15+acquisition*10**12+len(rows)*2*10**9;end=start+10**9
                    row=dict(arm=arm,trial=trial,warmup=trial<3,status='complete',
                        before=sensor(start-10,start-5),after=sensor(end+5,end+10),
                        stimulus_start_unix_ns=start,stimulus_end_unix_ns=end,
                        gap_start_unix_ns=end+11,gap_end_unix_ns=end+25000011,
                        after_gap=sensor(end+25000012,end+25000017),wall_elapsed_ms=1001,
                        stream_elapsed_ms=1000,gemm_iterations=16 if arm=='gemm' else 0)
                    if arm=='gemm':row['gemm_verification']=dict(expected_value=5120,shape=[16384,5120],
                        dtype='torch.bfloat16',all_equal=True,after_selected_endpoints=True,
                        observed_min=5120,observed_max=5120,first_values=[5120]*16)
                    if arm=='memory':row['memory_receipt']=dict(protocol='synthetic_private_memory_clock_v1',
                        underlying_protocol='memory_settle_v3',buffer_bytes=268435456,
                        scope='Native clock diagnostic only; CPUfixture',copies=32,wall_ms=1001,gpu_event_ms=1000)
                    rows.append(row)
                    samples.extend([sensor(start+100000000,start+100001000),sensor(start+700000000,start+700001000)])
            captures.append(dict(status='synthetic_pilot_complete_pending_independent_review',
                protocol=reader.CONFIG['protocol'],configuration=copy.deepcopy(reader.CONFIG),
                GPU_execution=True,model_loaded=False,producer_timing_qualified=False,serving_qualified=False,
                primary_J_per_token=None,acquisition=acquisition,gpu_uuid='GPU-owned',numerical_identity='c'*64,
                source_sha256='b'*64,versions=dict(torch='2.11.0+cu130',cuda_runtime='13.0'),hardware=copy.deepcopy(hardware),
                reason_bits=dict(software_power_cap=4,software_thermal=32,hardware_thermal=64),
                gemm_tensor_bytes=387973120,clock_samples=samples,rows=rows))
        return captures,native,expected

    def test_all54actions_retained_without_model_or_provenance_promotion(self):
        result=reader.analyze(*self.fixture())
        self.assertEqual(len(result['rows']),54);self.assertTrue(result['all_phase_windows_have_sensor_queries'])
        for field in ('terminal_Slurm_verified','archives_verified','process_provenance_verified',
                      'model_clock_comparability_qualified','producer_timing_qualified'):self.assertIs(result[field],False)
        self.assertIsNone(result['serving_goodput']);self.assertIsNone(result['primary_J_per_token'])

    def test_boundary_straddling_unfavorable_sample_is_retained(self):
        captures,native,expected=self.fixture();end=captures[0]['rows'][0]['stimulus_end_unix_ns']
        sample=copy.deepcopy(captures[0]['clock_samples'][0]);sample.update(query_start_unix_ns=end-10,query_end_unix_ns=end+10,sm_clock_mhz=1980)
        captures[0]['clock_samples'].append(sample);captures[0]['clock_samples'].sort(key=lambda r:r['query_start_unix_ns'])
        first=reader.analyze(captures,native,expected)['rows'][0]
        self.assertEqual(first['boundary_straddling_queries'],1);self.assertEqual(first['overlapping_sensor_queries'],3)
        self.assertEqual(first['observed_phase_sm_clock_range_mhz'],[1200,1980])

    def test_sampling_gap_is_visible_without_dropping_action(self):
        captures,native,expected=self.fixture();captures[0]['clock_samples']=captures[0]['clock_samples'][2:]
        result=reader.analyze(captures,native,expected)
        self.assertFalse(result['all_phase_windows_have_sensor_queries']);self.assertEqual(len(result['rows']),54)
        self.assertIsNone(result['rows'][0]['observed_phase_sm_clock_range_mhz'])

    def test_foreign_uuid_source_or_partial_cohort_rejected(self):
        for key,value in [('gpu_uuid','GPU-foreign'),('source_sha256','wrong'),('numerical_identity','wrong'),('model_loaded',True),('producer_timing_qualified',True)]:
            captures,native,expected=self.fixture();captures[1][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();captures[1]=copy.deepcopy(captures[0])
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();captures[2]['rows'].pop()
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)

    def test_sensor_error_thermal_or_bad_query_bracket_rejected(self):
        for mutation in (dict(gpu_uuid='GPU-foreign'),dict(thermal_active=True),dict(clock_event_reasons=32),dict(raw_power_limit_mw=550000),dict(query_end_unix_ns=0)):
            captures,native,expected=self.fixture();captures[0]['clock_samples'][0].update(mutation)
            with self.subTest(mutation=mutation),self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();captures[0]['sampler_error']='missing'
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)

    def test_phase_order_and_gap_endpoint_brackets_rejected(self):
        captures,native,expected=self.fixture();row=captures[0]['rows'][0];row['after']['query_start_unix_ns']=row['stimulus_end_unix_ns']-1
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();captures[0]['rows'][0]['gap_end_unix_ns']=1.5
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)

    def test_native_memory_or_gemm_correctness_failure_rejected(self):
        captures,native,expected=self.fixture();native['cases'][0]['correctness']='failed'
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();row=next(r for r in captures[0]['rows'] if r['arm']=='gemm');row['gemm_verification']['observed_min']=5119
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)
        captures,native,expected=self.fixture();row=next(r for r in captures[0]['rows'] if r['arm']=='memory');row['memory_receipt']['copies']=31
        with self.assertRaises(AssertionError):reader.analyze(captures,native,expected)

    def test_all_endpoints_retained_and_actual_wait_not_normalized(self):
        result=reader.analyze(*self.fixture());first=result['rows'][0]
        self.assertEqual(set(first['endpoints']),{'before','after','after_gap'})
        self.assertEqual(first['actual_wait_ms'],25)
        self.assertEqual(first['after_gap_query_delay_from_stimulus_ms'],25.000017)


if __name__=='__main__':unittest.main()
