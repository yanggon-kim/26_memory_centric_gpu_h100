"""Read-only independent clean native-service review; output only in preparation."""
import argparse,datetime as dt,hashlib,json,statistics,sys
from pathlib import Path
PREP=Path(__file__).resolve().parent;REPO=PREP.parents[1];sys.path.insert(0,str(REPO/'scripts'))
from h200_review_native_model import verified_process
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval,paired_ratio

def review(count):
 root=REPO/'h200/20261129_job16330883_priority/gpu1';unit=PREP/'native_service_review_16330883';inputs={}
 def pin(p):
  p=Path(p).resolve();inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
 def load(p):return json.loads(pin(p).read_text())
 session=load(root/'session.json');placement=load(unit/'results/placement_review_3.json');assert placement['placement_proofs_passed']==3
 statistical_environment=None
 if count==3:
  import numpy as np
  assert Path(sys.prefix).resolve()==Path(session['python']).parent.parent.resolve(), 'final bootstrap must use measurement environment'
  statistical_environment={'python_prefix':sys.prefix,'numpy_version':np.__version__,'python_version':sys.version}
 expected={f'{pattern}_{size}mib' for size in (1,512) for pattern in ('stream','stride17','gather','paged128')}|{'pointer_1mib_chains1','fma_blocks132'}
 groups={};processes=[]
 for acq in range(count):
  for n,fraction,sms in [(0,1.0,132),(1,.85,112),(2,.75,96)]:
   label=f'P2a_native_service_a{acq}_{n:02d}_sm{sms}'
   task=load(root.parent/'control'/(label+'.task.json'));result=load(root.parent/'control'/(label+'.result.json'));assert result['status']=='producer_finished' and result['exit_code']==0
   assert result['task_sha256']==inputs[str((root.parent/'control'/(label+'.task.json')).resolve())]
   proof=verified_process(root,label,'shoreline_native.py',session)
   for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[key])
   process=load(proof['process']);inner=load(root/'results/processes'/(label+'_inner.json'));assert inner['status']=='complete' and inner['exit_code']==0 and inner['source_freeze_identity']==session['frozen_source_identity']
   log=pin(root/inner['log']);assert inputs[str(log)]==inner['log_sha256'];cmd=inner['command'];assert cmd[0]=='/usr/bin/env' and str(Path(session['frozen_source_root'])/'scripts/shoreline_native.py') in cmd
   assert cmd[-2:]==['--gpu-uuid',session['gpu_uuid']] and '--pilot' in cmd and '--profile-case' not in cmd and 'profile' not in cmd
   assert int(cmd[cmd.index('--acquisition')+1])==acq and float(cmd[cmd.index('--fraction')+1])==fraction and cmd[cmd.index('--rounding')+1]=='nearest'
   run=load(root/'runs'/label/'run.json');assert run['status']=='complete' and run['acquisition_id']==acq and run['hardware']['uuid']==session['gpu_uuid']
   assert run['policy']['warmups']==3 and run['policy']['trials']==10 and run['policy']['seed']==20261013
   assert run['allocation']['actual_sm_count']==sms and {c['id'] for c in run['cases']}==expected and len(run['cases'])==10
   assert all(process['script_sha256'][k]==v for k,v in run['source_sha256'].items())
   processes.append({'label':label,'elapsed_s':process['elapsed_s'],'source_sha256':run['source_sha256']})
   for c in run['cases']:
    assert c['correctness']=='passed' and len(c['trials'])==10 and [t['trial'] for t in c['trials']]==list(range(10))
    assert c['stream_proof']['actual_sm_count']==sms and c['stream_proof']['green_context_id']==run['allocation']['green_context_id']
    assert 0<len(c['observed_smids'])<=sms and all(0<=i<132 for i in c['observed_smids'])
    assert c['physical_read_bytes'] is None and c['physical_write_bytes'] is None
    assert all(t['repetitions']>=1 and t['gpu_event_ms']>0 and all(t[k]['uuid']==session['gpu_uuid'] for k in ('hardware_before','hardware_after')) for t in c['trials'])
    point=groups.setdefault((c['id'],sms),{'condition':c['id'],'actual_sm_count':sms,'metadata':c['metadata'],'event_ms_acquisitions':[],'clocks':[]})
    assert point['metadata']==c['metadata'];point['event_ms_acquisitions'].append([t['gpu_event_ms']/t['repetitions'] for t in c['trials']]);point['clocks'].append(clock_qualification({'cases':[c]},proof['monitor']))
 assert len({json.dumps(p['source_sha256'],sort_keys=True) for p in processes})==1
 curves=[]
 for name in sorted(expected):
  points=[groups[(name,s)] for s in (132,112,96)];checks=[c for p in points for c in p['clocks']]
  pooled={m:max(c['clocks'][m]['maximum'] for c in checks)/min(c['clocks'][m]['minimum'] for c in checks) for m in ('sm_clock_mhz','memory_clock_mhz')}
  qualified=count==3 and all(c['passed'] for c in checks) and max(pooled.values())<=1.05
  for p in points:
   p['raw_median_ms_per_launch']=statistics.median(statistics.median(a) for a in p['event_ms_acquisitions']);p['event_ms']=hierarchical_interval(p['event_ms_acquisitions']) if qualified else None
   meta=p['metadata'];useful=meta.get('useful_read_bytes_per_launch',0)+meta.get('useful_write_bytes_per_launch',0)
   p['useful_payload_GB_s']=hierarchical_interval([[useful/t/1e6 for t in a] for a in p['event_ms_acquisitions']]) if qualified and useful else None
   p['latency_ratio_to_full']=paired_ratio(p['event_ms_acquisitions'],points[0]['event_ms_acquisitions']) if qualified else None
  curves.append({'condition':name,'qualified_three_point_native_curve':qualified,'pooled_clock_ratios':pooled,'points':points,'physical_HBM_bandwidth_GB_s':None,'decoder_prediction':None})
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
 result={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':'16330883','gpu_uuid':session['gpu_uuid'],'source_identity':session['frozen_source_identity'],'complete_acquisitions_reviewed':count,'timed_native_trials':count*3*10*10,'curves':curves,'qualified_curve_count':sum(c['qualified_three_point_native_curve'] for c in curves),'processes':processes,'input_sha256':inputs,'original_inputs_unchanged':True,'scope':'Same-board native controls at132/112/96SM, useful payload is not physical HBM bandwidth. FP32 arithmetic is not BF16 decoder throughput. No transfer to original-UUID eager threshold, current optimized decoder service, deployment/energy or area conclusions.'}
 result['statistical_environment']=statistical_environment
 out=unit/'results'/f'clean_service_review_a{count}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('curves','processes','input_sha256')}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--acquisitions',type=int,choices=(1,2,3),required=True);a=p.parse_args();review(a.acquisitions)
