"""Reproduce closed fullGPU traffic acquisitions; write only observer evidence."""
import argparse
import datetime as dt
import hashlib
import json
import statistics
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import valid_tokens,strict_reference_record,case_conditioning_verified
from h200_review_native_model import verified_process
from h200_short_traffic_campaign import replay_receipts
from h200_ncu_read import parse_csv
from shoreline_timeline import read
from shoreline_campaign import clock_qualification


def verify(root,count):
    root=root.resolve();inputs={}
    def pin(path):
        p=Path(path).resolve();inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
    def load(path):return json.loads(pin(path).read_text())
    def process(label,entry,session):
        proof=verified_process(root,label,entry,session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[key])
        record=load(proof['process'])
        for key in ('actual_loaded_supervisor_source_sha256','actual_loaded_driver_source_sha256'):
            if record.get(key):
                p=pin(root/'environment/source_snapshots'/(record[key]+'.py'));assert inputs[str(p)]==record[key]
        if '--config' in record['command']:pin(record['command'][record['command'].index('--config')+1])
        return proof,record
    session=load(root/'session.json');job=session['slurm_job_id']
    label='graph_b1_c4096_stock_f100_a0_proof_P2a_pilot_original_memory_settle_v3'
    proof=load(root/'results'/(label+'.json'));source=load(proof['run']);assert inputs[str(Path(proof['run']).resolve())]==proof['run_sha256']
    assert proof['qualified'] and proof['placement_passed'] and proof['actual_sm_count']==132
    assert proof['gpu_uuid']==session['gpu_uuid'] and proof['source_identity']==session['frozen_source_identity']
    process(label,'shoreline_restricted_decode.py',session)
    database=pin(root/'profiles'/(label+'.sqlite'));timeline=read(database,proof['allocation']['green_context_id'] or 0)
    assert timeline==proof['timeline'] and all(w['launches']>0 and w['graph_kernel_count']>0 for w in timeline['windows'])
    export=load(root/'results/processes'/(label+'_export.json'));assert export['status']=='complete' and export['exit_code']==0
    elog=pin(root/'logs'/(label+'_export.log'));assert inputs[str(elog)]==export['log_sha256']
    hf=load(root/'results/P2a_pilot_hf.json');assert strict_reference_record(hf,proof['run_sha256']) and hf['gpu_uuid']==session['gpu_uuid']
    assert hf['generated_tokens']==64 and (hf['batch'],hf['context'])==(1,4096)
    process('P2a_pilot_hf','hf_full_reference.py',session)
    adapter=pin(root/'environment/source_snapshots'/(hf['static_cache_gate']['adapter_sha256']+'.py'));assert inputs[str(adapter)]==hf['static_cache_gate']['adapter_sha256']
    expected=hf['trials'][0]['output_ids'];assert valid_tokens(source,expected) and source['cases'][0]['prompt_ids']==hf['prompt_ids']
    assert case_conditioning_verified(source,True,3)
    worker=type('Observer',(),{'root':root,'uuid':session['gpu_uuid']})()
    rows=[]
    for acq in range(count):
        clean_label=f'graph_b1_c4096_stock_f100_a{acq}_P2a_clean_original_memory_settle_v3'
        clean=load(root/'results'/(clean_label+'.json'));data=load(clean['run'])
        assert inputs[str(Path(clean['run']).resolve())]==clean['run_sha256'] and clean['status']=='complete'
        assert clean['gpu_uuid']==session['gpu_uuid'] and clean['source_identity']==session['frozen_source_identity']
        assert clean['sm_grant_matches_requested_scope'] and clean['actual_sm_count']==132
        assert valid_tokens(data,expected) and case_conditioning_verified(data,True,10)
        assert data['cases'][0]['prompt_ids']==hf['prompt_ids'] and data['engine_settings']==source['engine_settings']
        pp,record=process(clean_label,'shoreline_restricted_decode.py',session)
        clock=clock_qualification(data,pp['monitor']);assert clock==clean['clock'] and clean['qualified']==clock['passed']
        label=f'P2a_graph_b1_c4096_a{acq}';counter=load(root/'results'/(label+'.json'))
        provenance,record=process(label,'shoreline_replay.py',session)
        assert counter['gpu_uuid']==session['gpu_uuid'] and len(counter['ranges'])==1
        assert record['command'][record['command'].index('--replay-mode')+1]=='app-range'
        assert all(record['command'][record['command'].index(flag)+1]=='none' for flag in ('--clock-control','--cache-control'))
        receipts=replay_receipts(worker,counter,source['cases'][0],source['engine_settings'])
        for receipt in receipts:
            path=pin(receipt['source_run']);assert inputs[str(path)]==receipt['sha256'];native=load(path)
            cfg=load(record['command'][record['command'].index('--config')+1]);assert native['config']==cfg
            interval=load(path.parent/'selected_interval.json');assert interval['status']=='complete' and interval['ticks']==[4,5,6] and interval['timed_tokens']==3
            assert interval['trial'].endswith('_measured0')
            assert [r['tick'] for r in interval['ledger']]==[4,5,6]
            for item in interval['ledger']:
                assert item['output_token_counts']==[item['tick']+1]
                assert item['output_ids']==[expected[0][:item['tick']+1]]
        for item in counter['replays']['passes']:pin(root/item['publication'])
        imp=load(root/'results/processes'/(label+'_import.json'));assert imp['status']=='complete' and imp['exit_code']==0
        ilog=pin(root/'logs'/(label+'_import.log'));assert inputs[str(ilog)]==imp['log_sha256']
        ranges=parse_csv(ilog.read_text(),include_l2=True);assert ranges==counter['ranges'];artifact=pin(counter['counter_artifact'])
        value=next(iter(ranges.values()));assert value['dram__bytes_read.sum']>0 and value['dram__bytes_write.sum']>=0 and value['lts__t_bytes.sum']>0
        rows.append({'acquisition':acq,'clean_clock_original_gate_passed':clock['passed'],'clean_clock':clock,
            'raw_clean_median_ms_per_tick':statistics.median(t['wall_ms']/63 for t in data['cases'][0]['trials']),
            'raw_clean_scope':'Diagnostic only unless all3independent acquisitions and pooledclock/source gates pass.',
            'raw_physical_counter_ranges':ranges,'three_tick_token_denominator':3,
            'DRAM_read_bytes_per_selected_token':value['dram__bytes_read.sum']/3,
            'DRAM_write_bytes_per_selected_token':value['dram__bytes_write.sum']/3,
            'L2_total_requested_bytes_per_selected_token':value['lts__t_bytes.sum']/3,
            'counter_artifact_sha256':inputs[str(artifact)],'replay_receipts':receipts,'clean_bandwidth_GB_s':None})
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
    result={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':job,'gpu_uuid':session['gpu_uuid'],
        'NUM':session['frozen_source_identity'],'complete_acquisitions_independently_reproduced':count,
        'strict_full64_dual_HF_and_actual_fullGraph_proof_passed':True,'rows':rows,'input_sha256':inputs,
        'original_inputs_unchanged':True,'new_GPU_execution':False,'qualified_clean_latency_ms':None,'clean_bandwidth_GB_s':None,
        'scope':'Rawcurrent-sourceinstrumentedDRAM/L2ranges and exactoutputs/provenance rederived. Clock-rejected cleanreferences remain rejected. 3tickcounterrange is not63tickclean timing; no cleanBW, area/SRAM, energy orservingclaim. Backendactualattentionlengthmetadata remainsunavailable beyond controlledbarrier/cumulativeoutputledger.'}
    out=Path(__file__).parent/'results'/f'short_traffic_verification_a{count}_{job}.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--acquisitions',type=int,choices=(1,2,3),required=True);a=p.parse_args();verify(a.root,a.acquisitions)
