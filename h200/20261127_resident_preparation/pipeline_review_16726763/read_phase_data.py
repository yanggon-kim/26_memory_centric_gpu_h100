"""Independent data contracts only; terminal/archive/provenance review still required."""
import math

ORDERS = (('idle', 'memory', 'gemm'), ('gemm', 'idle', 'memory'),
          ('memory', 'gemm', 'idle'))
CONFIG = dict(protocol='synthetic_producer_clock_phase_v1', seed=20261013,
              seconds=1.0, gap_s=.025, warmups=3, trials=3,
              gemm_shape=[16384, 5120, 5120], gemm_dtype='bfloat16',
              gemm_fill='ones', memory_bytes=268435456,
              sample_period_s=.025, process_limit_s=240)


def number(value, minimum):
    assert type(value) in (int, float) and math.isfinite(value) and value >= minimum


def sensor(row, uuid, limit):
    assert row['gpu_uuid'] == uuid
    for key in ('query_start_unix_ns', 'query_end_unix_ns', 'clock_event_reasons'):
        assert type(row[key]) is int and row[key] >= 0
    assert row['query_start_unix_ns'] <= row['query_end_unix_ns']
    for key in ('sm_clock_mhz', 'memory_clock_mhz'): number(row[key], 1)
    number(row['raw_power_mw'], 0); number(row['raw_power_limit_mw'], 1)
    number(row['temperature_c'], 0)
    assert row['raw_power_limit_mw'] == limit
    assert row['thermal_active'] is False and not row['clock_event_reasons'] & 96


def read_native_control(data, expected):
    assert data['status'] == 'complete' and data['hardware']['uuid'] == expected['gpu_uuid']
    assert 'H200' in data['hardware']['name'] and data['hardware']['compute_capability'] == [9, 0]
    assert data['policy']['warmups'] == 3 and data['policy']['trials'] == 10
    assert data['policy']['seed'] == 20261013
    assert data['source_sha256'] == expected['native_sources']
    assert data['versions']['torch'] == '2.11.0+cu130'
    assert len(data['cases']) == 1
    case = data['cases'][0]
    assert case['id'] == 'stream_512mib' and case['correctness'] == 'passed'
    assert case['metadata']['pattern'] == 'stream' and case['metadata']['footprint_bytes'] == 536870912
    assert len(case['trials']) == 10
    for trial in case['trials']: number(trial['gpu_event_ms'], .000001)
    return data['hardware']


def read_acquisition(data, acquisition, expected, hardware):
    assert data['status'] == 'synthetic_pilot_complete_pending_independent_review'
    assert data['protocol'] == CONFIG['protocol'] and data['configuration'] == CONFIG
    assert data['GPU_execution'] is True and data['model_loaded'] is False
    assert data['producer_timing_qualified'] is False and data['serving_qualified'] is False
    assert data['primary_J_per_token'] is None and not data.get('sampler_error')
    assert data['acquisition'] == acquisition and data['gpu_uuid'] == expected['gpu_uuid']
    assert data['numerical_identity'] == expected['numerical_identity']
    assert data['source_sha256'] == expected['entry_sha256']
    assert data['versions'] == dict(torch='2.11.0+cu130', cuda_runtime='13.0')
    for key in ('uuid','name','compute_capability','sm_count','l2_bytes','total_memory_bytes','driver','power_limit_w'):
        assert data['hardware'][key] == hardware[key]
    assert data['reason_bits'] == dict(software_power_cap=4, software_thermal=32, hardware_thermal=64)
    assert data['gemm_tensor_bytes'] == 387973120
    samples = data['clock_samples']; assert samples
    limit = hardware['power_limit_w']*1000
    for sample in samples: sensor(sample, expected['gpu_uuid'], limit)
    assert all(a['query_end_unix_ns'] <= b['query_start_unix_ns'] for a,b in zip(samples,samples[1:]))
    rows = data['rows']; assert len(rows) == 18
    wanted = [(arm,i,i<3) for arm in ORDERS[acquisition] for i in range(6)]
    assert all(type(r['trial']) is int and type(r['warmup']) is bool for r in rows)
    assert [(r['arm'],r['trial'],r['warmup']) for r in rows] == wanted
    result = []
    for row in rows:
        assert row['status'] == 'complete'
        for key in ('stimulus_start_unix_ns','stimulus_end_unix_ns','gap_start_unix_ns','gap_end_unix_ns'):
            assert type(row[key]) is int
        before, after, gap = (row[name] for name in ('before','after','after_gap'))
        for endpoint in (before,after,gap): sensor(endpoint, expected['gpu_uuid'], limit)
        start, end = row['stimulus_start_unix_ns'], row['stimulus_end_unix_ns']
        assert before['query_end_unix_ns'] <= start < end <= after['query_start_unix_ns']
        assert after['query_end_unix_ns'] <= row['gap_start_unix_ns'] < row['gap_end_unix_ns'] <= gap['query_start_unix_ns']
        number(row['wall_elapsed_ms'],1000); number(row['stream_elapsed_ms'],.000001)
        if row['arm'] == 'gemm':
            count = row['gemm_iterations']; assert type(count) is int and 0 < count <= 32768 and count % 16 == 0
            verification = row['gemm_verification']
            assert verification['expected_value'] == 5120 and verification['shape'] == [16384,5120]
            assert verification['dtype'] == 'torch.bfloat16' and verification['all_equal'] is True
            assert verification['after_selected_endpoints'] is True
            assert verification['observed_min'] == verification['observed_max'] == 5120
            assert verification['first_values'] == [5120]*16
        else: assert row['gemm_iterations'] == 0
        if row['arm'] == 'memory':
            receipt = row['memory_receipt']
            assert receipt['protocol'] == 'synthetic_private_memory_clock_v1'
            assert receipt['underlying_protocol'] == 'memory_settle_v3' and receipt['buffer_bytes'] == 268435456
            assert receipt['scope'].startswith('Native clock diagnostic only;')
            copies=receipt['copies']; assert type(copies) is int and 0 < copies <= 32768 and copies % 32 == 0
            number(receipt['wall_ms'],1000); number(receipt['gpu_event_ms'],.000001)
        overlap = [s for s in samples if s['query_start_unix_ns'] < end and s['query_end_unix_ns'] > start]
        straddled = [s for s in overlap if s['query_start_unix_ns'] < start or s['query_end_unix_ns'] > end]
        result.append(dict(acquisition=acquisition,arm=row['arm'],trial=row['trial'],warmup=row['warmup'],
            endpoints={name:row[name] for name in ('before','after','after_gap')},
            actual_wait_ms=(row['gap_end_unix_ns']-row['gap_start_unix_ns'])/1e6,
            after_gap_query_delay_from_stimulus_ms=(gap['query_end_unix_ns']-end)/1e6,
            overlapping_sensor_queries=len(overlap),boundary_straddling_queries=len(straddled),
            observed_phase_sm_clock_range_mhz=[min(s['sm_clock_mhz'] for s in overlap),max(s['sm_clock_mhz'] for s in overlap)] if overlap else None,
            software_power_cap_sample_count=sum(bool(s['clock_event_reasons'] & 4) for s in overlap),
            other_reason_bits_observed=sorted({s['clock_event_reasons'] & ~4 for s in overlap}),
            model_or_performance_qualified=False))
    return result


def analyze(captures, native_control, expected):
    assert len(captures) == 3 and [d['acquisition'] for d in captures] == [0,1,2]
    hardware = read_native_control(native_control,expected)
    rows = [row for a,data in enumerate(captures) for row in read_acquisition(data,a,expected,hardware)]
    return dict(status='data_contracts_verified_provenance_pending',rows=rows,
        all_phase_windows_have_sensor_queries=all(r['overlapping_sensor_queries'] > 0 for r in rows),
        terminal_Slurm_verified=False,archives_verified=False,process_provenance_verified=False,
        model_clock_comparability_qualified=False,producer_timing_qualified=False,
        serving_goodput=None,physical_HBM_bandwidth_GB_s=None,primary_J_per_token=None,
        scope='Independent native data contracts only. All endpoints retained; overlapping and boundary-straddling sensor queries distinguished. Sample counts are not time-weighted duty cycles. Terminal Slurm, complete archive/local-input hashes and owned-process provenance remain mandatory before publishing measured native evidence; no model/serving qualification follows.')
