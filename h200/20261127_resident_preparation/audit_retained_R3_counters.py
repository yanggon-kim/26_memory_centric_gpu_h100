"""Read retained R3 profiler artifacts; write only observer evidence."""
import csv
import ast
import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'scripts'))
from h200_ncu_read import parse_csv
from h200_priority_campaign import strict_reference_record, valid_tokens
from h200_review_native_model import verified_process


def audit():
    root=REPO/'h200/20261127_job16210814_priority/gpu1_native_linker'
    inputs={}

    def pin(path):
        path=Path(path)
        if not path.is_absolute():path=REPO/path
        inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def load(path):return json.loads(pin(path).read_text())

    review=load(root/'results/P2a_L2_triplicate_review.json')
    assert review['status']=='three_instrumented_acquisitions_audited'
    assert review['clean_timing_clock_passed'] is False and review['clean_bandwidth'] is None
    session=load(root/'session.json')
    assert session['gpu_uuid']==review['gpu_uuid'] and session['frozen_source_identity']==review['source_freeze_identity']
    reference=load(review['reference']);hf=load(review['independent_HF'])
    run=pin(reference['run'])
    assert hf['status']=='passed' and hf['generated_tokens']==64
    assert hf['source_sha256']==inputs[str(run)] and hf['reference_outputs_identical']
    data=load(run);expected=data['cases'][0]['trials'][0]['output_ids']
    assert len(expected)==1 and len(expected[0])==64 and valid_tokens(data,expected)
    assert hf['prompt_ids']==data['cases'][0]['prompt_ids']
    assert len(hf['warmups'])==len(hf['trials'])==3
    assert all(t['output_ids']==expected for t in hf['warmups']+hf['trials'])
    strict_dual_HF=strict_reference_record(hf,inputs[str(run)])
    for label,entry in [(reference['id'],'shoreline_restricted_decode.py'),('graph_b1_c4096_traffic_hf','hf_full_reference.py')]:
        provenance=verified_process(root,label,entry,session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(provenance[key])
        if entry=='hf_full_reference.py':hf_snapshot=Path(provenance['entry_snapshot'])
    generate_cache_modes=[]
    for node in ast.walk(ast.parse(hf_snapshot.read_text())):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='model' and node.func.attr=='generate':
            values=[keyword.value for keyword in node.keywords if keyword.arg=='cache_implementation']
            assert len(values)==1 and isinstance(values[0],ast.Constant)
            generate_cache_modes.append(values[0].value)
    assert generate_cache_modes==['dynamic','dynamic']
    records=[]
    for previous in review['records']:
        result_path=pin(previous['result']);assert inputs[str(result_path)]==previous['result_sha256']
        result=load(result_path);assert result['status']=='complete' and result['token_denominator']==3
        process_path=pin(previous['producer']['path']);assert inputs[str(process_path)]==previous['producer']['sha256']
        process=load(process_path);assert process['status']=='complete' and process['exit_code']==0
        assert process['source_freeze_identity']==session['frozen_source_identity'] and result['gpu_uuid']==session['gpu_uuid']
        command=process['command']
        assert command[command.index('--replay-mode')+1]=='app-range'
        assert command[command.index('--clock-control')+1]=='none'
        assert command[command.index('--cache-control')+1]=='none'
        config=load(command[command.index('--config')+1])
        assert config['warmup_trials']==3 and config['trials']==3 and config['generated_tokens']==64
        assert config['batch_sizes']==[1] and config['context_lengths']==[4096]
        report=pin(previous['counter_artifact']);assert inputs[str(report)]==previous['counter_sha256']
        label=f'P2a_graph_b1_c4096_a{previous["acquisition"]}'
        provenance=verified_process(root,label,'shoreline_replay.py',session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(provenance[key])
        raw=pin(root/'logs'/(label+'_import.log')).read_text()
        metrics=parse_csv(raw,include_l2=True);assert len(metrics)==1
        values=next(iter(metrics.values()))
        assert values['dram__bytes_read.sum']/3==previous['physical_DRAM_read_bytes_per_token']
        assert values['dram__bytes_write.sum']/3==previous['physical_DRAM_write_bytes_per_token']
        assert values['lts__t_bytes.sum']/3==previous['L2_total_requested_bytes_per_token']
        lines=raw.splitlines();header=next(i for i,line in enumerate(lines) if line.startswith('"ID","Process ID"'))
        rows=[row for row in csv.DictReader(io.StringIO('\n'.join(lines[header:]))) if row.get('ID')]
        assert len(rows)==1
        record={'acquisition':previous['acquisition'],
                'recorded_profiler_replay_passes':int(rows[0]['profiler__replayer_passes']),
                'recorded_profiler_warmup_passes':int(rows[0]['profiler__replayer_passes_type_warmup']),
                'model_warmups_per_pass':config['warmup_trials'],
                'diagnostic_timed_requests_per_pass':config['trials'],
                'profiled_decoder_ticks':3,
                'physical_DRAM_read_bytes_per_token':previous['physical_DRAM_read_bytes_per_token'],
                'physical_DRAM_write_bytes_per_token':previous['physical_DRAM_write_bytes_per_token'],
                'L2_total_requested_bytes_per_token':previous['L2_total_requested_bytes_per_token'],
                'uncontrolled_cache_warning_present':'Running with uncontrolled GPU caches' in pin(root/'logs'/(label+'.log')).read_text()}
        records.append(record)
    assert len(records)==3 and all(r['recorded_profiler_replay_passes']==1 and r['recorded_profiler_warmup_passes']==0 for r in records)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in inputs.items())
    result={'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'original_job':'16210814','original_GPU_UUID':review['gpu_uuid'],'original_NUM':review['source_freeze_identity'],
            'status':'original_instrumented_traffic_totals_and_replay_metadata_reproduced_current_reference_gate_separate',
            'records':records,'input_sha256':inputs,'original_inputs_unchanged':True,
            'original_full64_dynamic_HF_passed':True,
            'original_process_source_idle_sampled_isolation_independently_reproduced':True,
            'current_strict_dual_HF_proved':strict_dual_HF,
            'saved_oracle_generate_cache_modes':generate_cache_modes,
            'saved_oracle_executes_unchanged_StaticCache_route':False,
            'current_strict_reference_scope_qualified':False,
            'new_GPU_measurements':False,'qualified_clean_bandwidth':None,
            'scope':'Original full optimized B1/C4096 instrumented three-step DRAM/L2 totals only. Older full64DynamicCache reference retained; matching unchangedStaticCache/currentstrictdualHF proof unresolved. Single recorded application-range replay pass; uncontrolled caches intentionally retained. No cold-cache guarantee, L2 hit rate, address-level exactly-once claim, clean bandwidth, restricted-arm explanation, current-device transfer or architectural SRAM conclusion.'}
    output=Path(__file__).parent/'results/retained_R3_counter_replay_audit_20261129.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'}))


if __name__=='__main__':audit()
