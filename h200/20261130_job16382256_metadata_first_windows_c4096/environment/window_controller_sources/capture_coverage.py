"""Bounded Nsight coverage on an already allocated exact-window pilot UUID.

Requires new frozen diagnostic entrypoints and an actual same-job pilot.
Profiles are separate3warm/3timed diagnostic processes, never timing estimators.
All raw outputs, trace exports, actual PID/UUID/source and ownership are checked.
"""
import argparse
import json
from pathlib import Path
import sys
import time
PREP=Path(__file__).resolve().parent
sys.path.insert(0,str(PREP.parent/'longoutput_first_preparation_20261130'))
from common import REPO,prepare,finish
from h200_priority_campaign import config,load,write,sha,publish,limitation
from capture_windows import pilot_inputs
from analyze_windows import read_capture
from event_window_coverage import read as structural_read
SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def main(args):
    worker,cutoff=prepare(args.root,args.session,2400,
        '# Exact-window actual event/kernel coverage\n\nBounded profiling only. Three separately supervised3warm/3timed routes. Source/full64outputs/UUID/actualPID/owned-process and read-only structural Nsight gates precede any certificate. Profiled durations never enter intrusion/timing estimates. Bandwidth and energy remainNA.\n')
    root=worker.root;result=dict(status='initializing',actual_supervised_GPU_capture_verified=False,routes={})
    inputs={}
    def pin(path):
        digest=sha(path);assert str(path) not in inputs or inputs[str(path)]==digest
        inputs[str(path)]=digest
    try:
        for name in ('shoreline_decode.py','shoreline_exact_window.py','controlled_vllm_experiments.py','h200_session.py'):
            assert sha(REPO/'scripts'/name)==sha(worker.script/name)
        sources=root/'environment/window_coverage_controller_sources';sources.mkdir()
        for path in PREP.glob('*.py'):(sources/path.name).write_bytes(path.read_bytes())
        prior,expected,signature=pilot_inputs(args.pilot_root,worker,args.context)
        pilot_root=args.pilot_root.resolve();pilot_outcome=pilot_root/'results/worker_outcome.json'
        pin(pilot_outcome);pin(pilot_root/'session.json')
        reference=prior['reference'];pin(Path(reference['run']));pin(Path(reference['HF']))
        for saved in prior['pilot_rows']:
            for path,digest in saved['input_sha256'].items():assert sha(path)==digest;inputs[path]=digest
        for route,condition in (('control','control_before'),('wall_control','wall_control'),('event_treatment','event_treatment')):
            assert cutoff-time.time()>=1110,'complete bounded profile/export/publication allowance does not fit'
            label=f'window_c{args.context}_profile_{route}'
            cfg=load(config(root,'graph',args.context,3,1))
            cfg['decode_conditioning']=dict(protocol='memory_settle_v3',seconds=1.,buffer_bytes=268435456,scope='conditioned_decode_only')
            path=root/'configs'/(label+'.json');write(path,cfg);out=root/'runs'/label;prefix=root/'profiles'/label
            command=[worker.cuda/'bin/nsys','profile','--trace=cuda,nvtx','--cuda-graph-trace=node','--sample=none',
                '--cpuctxsw=none','--capture-range=nvtx','--nvtx-capture=decode','--capture-range-end=stop',
                '--force-overwrite=true','--output',prefix,worker.py,worker.script/'shoreline_decode.py',
                '--config',path,'--gpu-uuid',worker.uuid,'--output',out,'--mode','timing','--generated-tokens','64','--ordinary-control']
            if condition!='control_before':command.append('--window-endpoints')
            if condition=='wall_control':command.append('--window-wall-control')
            command.append('--window-proof-ranges')
            proc=worker.execute(label,command,timeout=900)
            assert proc['status']=='complete' and not proc['monitor']['failure']
            extracted=read_capture(root,label,condition,0,expected,worker.settings,trials=3,profile=True)
            assert extracted['signature']==signature
            assert all(t['window_profile_annotations']['span_prefix']=='exact_window_span/' and
                t['window_profile_annotations']['record_prefix']=='exact_window_record/' for t in load(extracted['run'])['cases'][0]['trials'])
            actor=extracted['actor_pid']
            samples=[json.loads(line) for line in Path(proc['monitor']['source']).read_text().splitlines()]
            assert any(actor in row['pids'] for row in samples),'trace actor was not observed as owned GPU process'
            report=prefix.with_suffix('.nsys-rep');assert report.is_file() and report.stat().st_size>0
            database=prefix.with_suffix('.sqlite')
            export=worker.execute(label+'_export',[worker.cuda/'bin/nsys','export','--type=sqlite','--output='+str(database),report],gpu=False,timeout=180)
            assert export['status']=='complete' and export['exit_code']==0
            assert sha(root/export['log'])==export['log_sha256']
            pin(database)
            structure=structural_read(database,actor,worker.uuid,events_expected=condition!='wall_control')
            structural_path=root/'results'/(label+'_structure.json');write(structural_path,structure);pin(structural_path)
            assert structure['kernel_event_structure_verified'],'actual stream/kernel/copy coverage rejected; inspect saved structural report'
            for path,digest in extracted['input_sha256'].items():assert sha(path)==digest;inputs[path]=digest
            for source in (report,database,root/'results/processes'/(label+'_export.json'),root/export['log']):pin(source)
            # Verify the read-only parser did not change the recorded database.
            pin(database)
            result['routes'][route]=dict(row=extracted,structure=structure,database=str(database),database_sha256=sha(database),
                report=str(report),report_sha256=sha(report),actor_pid=actor,export_process=str(root/'results/processes'/(label+'_export.json')))
            write(root/'results/coverage_routes.json',result['routes'])
            publish(root,'H200 exact-window coverage: publish actual '+route+' outputs/source/ownership and structural event proof')
        for path,digest in inputs.items():assert sha(path)==digest
        result.update(status='three_window_event_stream_coverage_verified',actual_supervised_GPU_capture_verified=True,
            inputs_unchanged=True,job_id=worker.settings['slurm_job_id'],gpu_uuid=worker.uuid,
            source_identity=worker.settings['frozen_source_identity'],context=args.context,signature=signature,
            pilot_root=str(pilot_root),pilot_outcome_sha256=sha(pilot_outcome),input_sha256=inputs,
            clean_timing_qualified=False,physical_bandwidth_GB_s=None,primary_J_per_token=None,
            scope='Actual same-source/pair-independent singleUUID optimized whole-step event/kernel/copy coverage only. Profile timings excluded from statistics. Intrusion/source/clock3x10and matched physical byte join remain independent requirements.')
        write(root/'results/event_stream_coverage.json',result)
    except BaseException as error:
        result.update(status='failed_or_partial_coverage',error=repr(error))
        limitation(root,'exact_window_event_coverage',repr(error),'results/worker_outcome.json; logs; profiles',
            'Bounded3warm3profile routes, full64dualHF/prior same-job pilot and exact actual source/UUID/PID/ownership/stream/copy checks',
            'Retain raw traces, partials and first failure. Investigate actual missing/multistream evidence before bounded repair; no fabricated coverage or bandwidth acceptance')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\nActual disposition: '+result['status']+'. Profiled timing is excluded; bandwidth/energy remainNA.\n')
        finish(root,'H200 exact windows: publish actual bounded coverage outcome before sealing')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--pilot-root',type=Path,required=True);parser.add_argument('--context',type=int,choices=(4096,16384,32704),default=4096)
    main(parser.parse_args())
