"""Allocated isolated full-length decode cohort, with exact-scope evidence reuse."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from common import REPO,prepare,finish
from h200_priority_campaign import config,load,write,sha,valid_tokens,strict_reference_record,publish,limitation
from h200_clock_conditioning_pilot import conditioning_gate
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval
SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def main(args):
    root=args.root;tokens=args.generated_tokens;ticks=tokens-1
    minimum=3900 if args.reference_only and tokens==4096 else 3600
    worker,cutoff=prepare(root,args.session,minimum,
        f'# Conditioned eager output{tokens}\n\nB1/C4096/BF16,seed20261013,memory_settle_v3. Original source/output/conditioning/clock/isolation gates.3independent acquisitions/10timed trials required. Retained HF is correctness-only, never timing transfer. Same-device resumption records verified relocation and preserves old sealed roots. No crossUUID/source timing pooling; no tails,injection,ordinaryserving,physicalBW or energy acceptance.\n')
    root=worker.root;UUID=worker.uuid;NUM=worker.settings['frozen_source_identity']
    rows=[];expected=None;pilot_elapsed=None;anchor={};result={'status':'initializing','complete_acquisition_set':False,'qualified_timing_baseline':False}
    def produce(label,trials):
        cfg=load(config(root,'eager',4096,trials,1));cfg.update(generated_tokens=tokens,
            decode_conditioning={'protocol':'memory_settle_v3','seconds':1.0,'buffer_bytes':268435456,'scope':'conditioned_decode_only'})
        cfg_path=root/'configs'/(label+'.json');write(cfg_path,cfg);out=root/'runs'/label
        proc=worker.execute(label,[worker.py,worker.script/'controlled_vllm_experiments.py','--config',cfg_path,
            '--gpu-uuid',UUID,'--mode','timing','--generated-tokens',str(tokens),'--output',out],timeout=1500 if tokens==4096 else 900)
        source=out/'run.json';data=load(source)
        assert proc['status']=='complete' and not proc['monitor']['failure']
        assert proc['source_freeze_identity']==NUM and data['hardware']['uuid']==UUID
        assert valid_tokens(data,expected) and conditioning_gate(data,True,trials)
        c=data['cases'][0];assert (c['batch_size'],c['context_length'],c['generated_tokens'])==(1,4096,tokens)
        assert len(c['trials'])==trials and all(t['decode_iterations']==ticks for t in c['trials'])
        assert data['config']['precision']=='BF16' and data['config']['seed']==20261013
        assert data['engine_settings']['enforce_eager'] is True and data['engine_settings']['compilation_config']=={'mode':0}
        identity={'prompt_ids':c['prompt_ids'],'engine_settings':dict(data['engine_settings'],model='verified-model-archive'),'versions':data['versions'],
            'revision':data['config']['model_revision'],'model_config_sha256':data['config']['config_sha256']}
        if anchor:assert identity==anchor, 'pilot/acquisition input or effective runtime settings changed'
        else:anchor.update(identity)
        clock=clock_qualification(data,proc['monitor']['source'])
        row={'id':label,'gpu_uuid':UUID,'source_identity':NUM,'run':str(source),'run_sha256':sha(source),
            'process':str(root/'results/processes'/(label+'.json')),'clock':clock,'generated_tokens':tokens,
            'timed_decode_ticks':ticks,'timed_trials':trials,'step_ms':[t['wall_ms']/ticks for t in c['trials']],
            'gpu_event_step_ms':[t['cuda_event_ms']/ticks for t in c['trials']],
            'tokens_s':[t['tokens_per_s'] for t in c['trials']],'producer_elapsed_s':proc['elapsed_s']}
        write(root/'results'/(label+'.json'),row);return row,data
    try:
        inventory=worker.execute('inventory',[worker.py,worker.script/'inventory.py','--gpu-uuid',UUID,'--check-cuda','--output',root/'environment/inventory.json'],timeout=180)
        assert inventory['status']=='complete'
        pilot,data=produce(f'P4b_eager{tokens}_pilot',3);pilot_elapsed=pilot['producer_elapsed_s'];expected=data['cases'][0]['trials'][0]['output_ids']
        reference_admission=None
        if tokens==2048 and args.retained_root is not None:
            from retained_reference import original,admit,OutputMismatch
            retained=original(args.retained_root)
            try:
                reference_admission=admit(retained,data,worker.settings)
            except OutputMismatch:
                raise  # Never replace a disagreeing eligible oracle by recapture.
            except AssertionError as error:
                write(root/'results/retained_reference_ineligible.json',dict(error=repr(error),scope='Original proof retained; fresh full-length HF required.'))
        if reference_admission is None:
            hf_path=root/f'results/P4b_eager{tokens}_pilot_hf.json'
            hf_proc=worker.execute(f'P4b_eager{tokens}_pilot_hf',[worker.py,worker.script/'hf_full_reference.py','--source-run',pilot['run'],
                '--gpu-uuid',UUID,'--output',hf_path],timeout=2400 if tokens==4096 else 1200)
            assert hf_proc['status']=='complete' and strict_reference_record(load(hf_path),pilot['run_sha256'])
            assert load(hf_path)['generated_tokens']==tokens and load(hf_path)['gpu_uuid']==UUID
            reference_admission=dict(status='fresh_full_length_dualHF_passed',HF_reference=str(hf_path),HF_reference_sha256=sha(hf_path))
        write(root/'results/reference_admission.json',reference_admission)
        write(root/'results/pilot_gate.json',dict(strict_full_length_reference='passed',generated_tokens=tokens,clock=pilot['clock'],run=pilot['run'],reference_admission=reference_admission))
        publish(root,f'H200 longoutput{tokens}: publish complete full-length reference agreement and unchanged pilot clock gate')
        if args.reference_only:
            result.update(status='full_length_reference_captured',reference_admission=reference_admission,generated_tokens=tokens,
                pilot_clock=pilot['clock'],scope='Full-length correctness/pilot only; no3acquisition timing acceptance.')
            return
        if tokens==2048 and reference_admission['status']=='exact_full2048_retained_HF_output_agreement':
            prior=load(args.retained_root/'results/worker_outcome.json')
            prior_session=load(args.retained_root/'session.json')
            if prior_session['gpu_uuid']==UUID and prior_session['frozen_source_identity']==NUM:
                reviewed=load(args.retained_root/'results/partial_CPU_review.json')
                assert reviewed['complete_acquisitions']==2 and reviewed['inputs_unchanged']
                for source,digest in reviewed['input_sha256'].items():assert sha(source)==digest
                assert [row['acquisition'] for row in prior['rows']]==[0,1]
                assert all(row['clock']['passed'] and row['gpu_uuid']==UUID and row['source_identity']==NUM for row in prior['rows'])
                from retained_reference import resumed_rows
                rows.extend(resumed_rows(retained,worker.settings,prior,reviewed))
                result['resumed_same_device_cohort']=dict(original_root=str(args.retained_root),old_acquisitions=[0,1],
                    verified_model_runtime_relocation=reference_admission['verified_asset_identity'],scope='Same physical UUID/NUM/numerical settings, independently acquired across allocations. Old sealed partial is not rewritten.')
                write(root/'results/acquisitions.json',rows)
        if not pilot['clock']['passed']:
            limitation(root,f'longoutput{tokens}_pilot_clock','Original whole-window clock envelope failed; no quantitative expansion',
                'results/pilot_gate.json','Separate output-length treatment with fixed memory_settle_v3 and full-length dynamic/unchangedStaticCache reference',
                'Retain failed pilot; no favorable-clock resampling or transfer to ordinary/optimized timing')
            result['status']='blocked_pilot_clock';return
        observed=[row['producer_elapsed_s'] for row in rows]
        for acquisition in range(len(rows),3):
            available=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            estimate=max(300,(max(observed)*1.25+60) if observed else pilot_elapsed*(13/6)*1.25+60)
            write(root/'results/acquisition_budget.json',{'acquisition':acquisition,'available_s':available,
                'estimated_next_s':estimate,'publication_margin_s':120,'admitted':available>=estimate+120,'observed_s':observed,
                'scope':'Staged analytical admission; all3independent acquisitions required, no guarantee against preemption.'})
            if available<estimate+120:break
            row,_=produce(f'P4b_eager{tokens}_a{acquisition}',10);row['acquisition']=acquisition
            rows.append(row);observed.append(row['producer_elapsed_s']);write(root/'results/acquisitions.json',rows)
            publish(root,f'H200 eager {tokens}-output acquisition {acquisition}: persist complete {ticks}-tick trials and original clock gate')
            if not row['clock']['passed']:break
        complete=len(rows)==3
        pooled={k:max(r['clock']['clocks'][k]['maximum'] for r in rows)/min(r['clock']['clocks'][k]['minimum'] for r in rows)
                for k in ('sm_clock_mhz','memory_clock_mhz')} if rows and all('clocks' in r['clock'] for r in rows) else {}
        qualified=complete and all(r['clock']['passed'] for r in rows) and len(pooled)==2 and all(v<=1.05 for v in pooled.values())
        result.update(status='complete_pending_independent_review' if qualified else 'partial_or_clock_unqualified',complete_acquisition_set=complete,
            qualified_timing_baseline=qualified,acquisitions=len(rows),pooled_clock_ratios=pooled,
            generated_tokens=tokens,timed_ticks_per_trial=ticks,conditioning='memory_settle_v3',rows=rows,reference_admission=reference_admission,
            scope='Aggregate fullGPU conditioned eager decode at this output length only. No per-token tails,prompt injection,other output lengths,cleanserving,physicalBW or primaryenergy qualification.')
        if qualified:
            result.update(ms_per_tick=hierarchical_interval([r['step_ms'] for r in rows]),tokens_per_s=hierarchical_interval([r['tokens_s'] for r in rows]))
        if not qualified:limitation(root,f'longoutput{tokens}_cohort','Three-acquisition and pooled original clock qualification did not all pass',
            'results/acquisitions.json; results/acquisition_budget.json','Fresh outputtokenscohort, full-length strict dualHF and unchanged3x10/clock/source/UUID/isolation rules',
            'Preserve partials and rejected clocks; no interpolation, resampling or crossUUID/source pooling')
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,f'longoutput{tokens}_controller',repr(error),'logs and results/processes',
            'Canonical frozen producers and original full-length output/phase/source/clock/isolation gates; own new output length',
            'Inspect actual first failure and retain partials before a bounded identified repair')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\n## Actual disposition\n\n'+json.dumps({k:v for k,v in result.items() if k!='rows'})+'\n')
        finish(root,f'H200 longoutput{tokens}: publish completed/partial baseline and remaining scope before sealed archive')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--generated-tokens',type=int,choices=(2048,4096),default=2048)
    parser.add_argument('--retained-root',type=Path);parser.add_argument('--reference-only',action='store_true')
    main(parser.parse_args())
