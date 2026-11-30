"""Full32704-context physical counters; original canonical GPU producers."""
import argparse
import json
from pathlib import Path
import time
from common import prepare,finish
from h200_priority_campaign import load,write,sha,publish,limitation


def main(args):
    worker,cutoff=prepare(args.root,args.session,2400,
        '# Full32K physical traffic\n\nB1/C32704,64outputs,capacity32768. Three independent conditioned optimized physical DRAM/L2 captures required. Full64dynamic/unchangedStaticCache reference and actual graph placement required. Clean bandwidth and energy remain NA without a matched clean window and intrusion calibration.\n')
    root=worker.root;UUID=worker.uuid;NUM=worker.settings['frozen_source_identity']
    result=dict(status='initializing',GPU_uuid=UUID,source_identity=NUM,context=32704,
        complete_counter_acquisition_set=False,scientific_timing_qualified=False,
        clean_bandwidth_GB_s=None,primary_J_per_token=None,acquisitions=[],
        scope='Physical DRAM/L2counts for conditioned optimized fullGPUticks4-6only. No matched clean3tick denominator,intrusion/clock-qualified BW,energy or causal context comparison.')
    try:
        from types import SimpleNamespace
        from h200_native_counter_campaign import main as native_counter
        from h200_short_traffic_campaign import replay_receipts
        native_counter(SimpleNamespace(root=root,session=root/'session.json'))
        native=load(root/'results/native_counter_disposition.json')
        assert native['status']=='permission_functional_counter_pilot_passed'
        limitation(root,'traffic32k_timing_join_pending',
            'Raw3tick physical byte counts have no matched clean3tick wall/clock endpoints and measured intrusion calibration; cleanGB/s and energy stayNA.',
            'results/P2a_graph_b1_c32704_a*.json',
            'Fresh currentUUID/source known-byte control, actual graph placement proof, full64strict dualHF and3independent raw ranges. Prior single32Kcapture and rejected timing cohorts retained separately.',
            'Versioned exact-window timing/clock/intrusion adapter at safe source boundary; no63tick/profiler denominator or crossUUID/source pooling.')
        limitation(root,'context_capacity_comparison_scope',
            'Current32Kmax_model_len32768 differs from previous8Kmax_model_len8256. Raw rows are separate workload/capacity observations, not an isolated context-length comparison.',
            'configs and results/current_reference; prior8Kexternalreview',
            'Explicitly retain configured capacities, same actualGPU/source and full64proofs; do not pool/difference old rows as causal context effect',
            'Prepare matched fixed-capacity context controls in a new versioned treatment before causal context/BW inference.')
        pilot=worker.case('graph',1.,0,pilot=True,stock=True,suffix='_traffic32k_pilot',context=32704,conditioned=True)
        assert pilot['qualified'] and worker.reference(pilot['run'],'traffic32k_pilot')
        reference=load(pilot['run']);expected=reference['cases'][0]
        assert expected['context_length']==32704 and expected['generated_tokens']==64
        worker.expected=expected['trials'][0]['output_ids']
        result['current_reference']=dict(run=pilot['run'],sha256=sha(pilot['run']),actual_graph_placement=pilot['placement_passed'])
        publish(root,'H200 long-output-firsttraffic32K: preserve known-byte permission, actual graph placement and full64dualHF gates')
        observed=[]
        for acquisition in range(3):
            available=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            estimate=max(600,max(observed)*1.25+180) if observed else 900
            write(root/'results/acquisition_budget.json',dict(acquisition=acquisition,available_s=available,
                estimated_next_s=estimate,observed_s=observed,admitted=available>=estimate+120,
                scope='Scheduling estimate only; incomplete captures retained under preemption or deadline.'))
            if available<estimate+120:break
            began=time.monotonic()
            worker.traffic(engine='graph',context=32704,batch=1,acquisitions=[acquisition],
                reference_case=expected,include_l2=True,conditioned=True)
            source=root/'results'/f'P2a_graph_b1_c32704_a{acquisition}.json'
            value=load(source);assert value['status']=='complete'
            receipts=replay_receipts(worker,value,expected,reference['engine_settings'])
            row=dict(acquisition=acquisition,counter_result=str(source),sha256=sha(source),
                exact_replay_receipts=receipts,ranges=value['ranges'],elapsed_s=time.monotonic()-began,
                clean_bandwidth_GB_s=None)
            result['acquisitions'].append(row);observed.append(row['elapsed_s'])
            write(root/'results/traffic32k_capture.json',result)
            publish(root,f'H200 long-output-firsttraffic32K: checkpoint independent physical acquisition{acquisition}; exact scope only')
        result.update(status='complete_capture_pending_independent_review' if len(observed)==3 else 'partial_budget',
            complete_counter_acquisition_set=len(observed)==3)
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'traffic32k_controller',repr(error),'results/worker_outcome.json; logs and results/processes',
            'Frozen canonical counter/graph/HFproducers on assignedGPU0; independent actual source/output/phase/placement/permission and owned-process gates',
            'Review preserved first failure and partials before bounded repair; no cleanBW,timing or energy admission')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as f:f.write('\nActual disposition: '+json.dumps({k:v for k,v in result.items() if k!='acquisitions'})+'\n')
        finish(root,'H200 full32K: publish complete/partial physical captures before sealing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    main(parser.parse_args())
