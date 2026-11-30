"""Read-only terminal review of three independent physical counter ranges on one context."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO=next(path for path in Path(__file__).resolve().parents if (path/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import valid_tokens,strict_reference_record,case_conditioning_verified
from h200_review_native_model import verified_process
from h200_short_traffic_campaign import replay_receipts
from h200_ncu_read import parse_csv
from shoreline_timeline import read as timeline_read


from review_longoutput import terminal


def review(root,job,context=32704):
    selected=[terminal(job)]
    assert context in (8192,16384,32704)
    tag={8192:'8k',16384:'16k',32704:'32k'}[context]
    root=root.resolve();inputs={}
    def pin(path):
        path=Path(path).resolve();digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if str(path) in inputs:assert inputs[str(path)]==digest,'input changed'
        inputs[str(path)]=digest
        return path
    def load(path):return json.loads(pin(path).read_text())
    def process(label,entry,session):
        proof=verified_process(root,label,entry,session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[key])
        record=load(proof['process'])
        allocation=record['allocation_verification']
        assert allocation['job_id']==session['slurm_job_id'] and allocation['hostname']==session['expected_hostname']
        assert allocation['state']=='RUNNING'
        if '--config' in record['command']:pin(record['command'][record['command'].index('--config')+1])
        return record
    session=load(root/'session.json');outcome=load(root/'results/worker_outcome.json')
    if not outcome.get('complete_counter_acquisition_set'):
        return dict(status='retained_partial_or_failed',own_step=selected[0],outcome=outcome,
                    clean_bandwidth_GB_s=None,scope='Incomplete raw capture; no timing or physical comparison accepted.')
    assert len(outcome['acquisitions'])==3
    native=load(root/'results/native_counter_disposition.json')
    assert native['status']=='permission_functional_counter_pilot_passed'
    assert native['gpu_uuid']==session['gpu_uuid'] and native['source_identity']==session['frozen_source_identity']
    process('P0_native_L2_counter','shoreline_native.py',session)
    native_source=load(native['native_run']);assert inputs[str(Path(native['native_run']).resolve())]==native['native_run_sha256']
    assert native_source['status']=='complete' and native_source['cases'][0]['correctness']=='passed'
    assert parse_csv(pin(root/'logs/P0_native_L2_counter_import.log').read_text(),include_l2=True)==native['ranges']
    label=f'graph_b1_c{context}_stock_f100_a0_proof_traffic{tag}_pilot_original_memory_settle_v3'
    pilot=load(root/'results'/(label+'.json'));source=load(pilot['run'])
    assert inputs[str(Path(pilot['run']).resolve())]==pilot['run_sha256']
    assert pilot['qualified'] and pilot['placement_passed'] and pilot['actual_sm_count']==132
    assert source['engine_settings']['max_model_len']==max(8192,context+64)
    assert pilot['gpu_uuid']==session['gpu_uuid'] and pilot['source_identity']==session['frozen_source_identity']
    process(label,'shoreline_restricted_decode.py',session)
    timeline=timeline_read(pin(root/'profiles'/(label+'.sqlite')),pilot['allocation']['green_context_id'] or 0)
    assert timeline==pilot['timeline']
    assert all(window['launches']>0 and window['graph_kernel_count']>0 for window in timeline['windows'])
    hf=load(root/f'results/traffic{tag}_pilot_hf.json')
    assert strict_reference_record(hf,pilot['run_sha256']) and hf['gpu_uuid']==session['gpu_uuid']
    assert (hf['batch'],hf['context'],hf['generated_tokens'])==(1,context,64)
    process(f'traffic{tag}_pilot_hf','hf_full_reference.py',session)
    expected=hf['trials'][0]['output_ids']
    assert valid_tokens(source,expected) and case_conditioning_verified(source,True,3)
    assert source['cases'][0]['prompt_ids']==hf['prompt_ids']
    worker=type('Observer',(),dict(root=root,uuid=session['gpu_uuid']))()
    rows=[]
    for acquisition in range(3):
        label=f'P2a_graph_b1_c{context}_a{acquisition}'
        counter=load(root/'results'/(label+'.json'))
        record=process(label,'shoreline_replay.py',session)
        assert counter['gpu_uuid']==session['gpu_uuid'] and counter['acquisition']==acquisition
        assert counter['status']=='complete' and counter['ordinary_latency'] is None
        assert record['command'][record['command'].index('--replay-mode')+1]=='app-range'
        assert all(record['command'][record['command'].index(flag)+1]=='none' for flag in ('--clock-control','--cache-control'))
        receipts=replay_receipts(worker,counter,source['cases'][0],source['engine_settings'])
        config=load(record['command'][record['command'].index('--config')+1])
        for receipt in receipts:
            path=pin(receipt['source_run']);assert inputs[str(path)]==receipt['sha256']
            replay=load(path);assert replay['config']==config
            interval=load(path.parent/'selected_interval.json')
            assert interval['status']=='complete' and interval['ticks']==[4,5,6] and interval['timed_tokens']==3
            assert interval['trial'].endswith('_measured0')
            assert [row['tick'] for row in interval['ledger']]==[4,5,6]
            for row in interval['ledger']:
                assert row['output_token_counts']==[row['tick']+1]
                assert row['output_ids']==[expected[0][:row['tick']+1]]
        for value in counter['replays']['passes']:pin(root/value['publication'])
        imported=load(root/'results/processes'/(label+'_import.json'))
        assert imported['status']=='complete' and imported['exit_code']==0
        log=pin(root/'logs'/(label+'_import.log'));assert inputs[str(log)]==imported['log_sha256']
        ranges=parse_csv(log.read_text(),include_l2=True);assert ranges==counter['ranges'] and len(ranges)==1
        pin(counter['counter_artifact'])
        metrics=next(iter(ranges.values()))
        assert metrics['dram__bytes_read.sum']>0 and metrics['dram__bytes_write.sum']>=0 and metrics['lts__t_bytes.sum']>0
        rows.append(dict(acquisition=acquisition,raw_physical_counter_ranges=ranges,
            selected_ticks=[4,5,6],token_denominator=3,
            DRAM_read_bytes_per_selected_token=metrics['dram__bytes_read.sum']/3,
            DRAM_write_bytes_per_selected_token=metrics['dram__bytes_write.sum']/3,
            L2_total_requested_bytes_per_selected_token=metrics['lts__t_bytes.sum']/3))
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in inputs.items())
    return dict(status=f'three_independent{tag}physical_captures_verified',reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        own_step=selected[0],gpu_uuid=session['gpu_uuid'],source_identity=session['frozen_source_identity'],
        rows=rows,input_sha256=inputs,inputs_unchanged=True,clean_bandwidth_GB_s=None,primary_J_per_token=None,
        context=context,scope=f'Conditioned optimized fullGPU B1/C{context}. Physical3tick DRAM/L2totals only, original replay outputs/units/source/placement/ownership verified. No clean timing,bandwidth,energy,causal context or address-level savings claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--job',required=True)
    parser.add_argument('--context',type=int,choices=(8192,16384,32704),default=32704)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation')
    assert not args.output.resolve().is_relative_to(args.root.resolve())
    result=review(args.root,args.job,args.context)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({key:value for key,value in result.items() if key not in ('input_sha256','outcome')})
