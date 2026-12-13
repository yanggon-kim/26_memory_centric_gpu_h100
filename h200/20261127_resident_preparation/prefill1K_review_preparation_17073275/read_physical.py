"""Terminal-only fresh1K whole/chunk256 physical totals; no timing/BW join."""
import argparse,datetime as dt,hashlib,importlib.util,json,sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
SOURCE_AT_IMPORT=Path(__file__).read_bytes()
JOB='17073275';PROTOCOL='resident_prefill_selected_v1';CONDITIONS=('whole','chunk256')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def complete_pairs(rows):
 assert all(type(r['acquisition']) is int and r['acquisition'] in range(3) and r['condition'] in CONDITIONS for r in rows)
 pairs=[(r['acquisition'],r['condition']) for r in rows];assert len(pairs)==len(set(pairs))
 return set(pairs)=={(a,c) for a in range(3) for c in CONDITIONS}

def counter_command(session,root,label,cfg,acquisition,condition):
 assert type(acquisition) is int and acquisition in range(3) and condition in CONDITIONS
 scripts=Path(session['frozen_source_root'])/'scripts'
 return list(map(str,[Path(session['cuda_home'])/'bin/ncu','--replay-mode','app-range','--clock-control','none',
  '--cache-control','none','--nvtx','--nvtx-include','prefill_selected/',
  '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
  '--export',root/'profiles'/(label+'.ncu-rep'),session['python'],'-X','faulthandler',scripts/'h200_prefill_replay.py',
  '--config',cfg,'--gpu-uuid',session['gpu_uuid'],'--output',root/'runs'/label,
  '--acquisition',str(acquisition),'--profile-condition',condition,'--external-profiler','--selected-condition-only']))

def positive_metrics(values):
 assert len(values)==1
 for row in values.values():
  assert all(type(row[k]) in (int,float) and math.isfinite(row[k]) for k in ('dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum','gpu__time_duration.sum'))
  assert row['dram__bytes_read.sum']>0 and row['dram__bytes_write.sum']>=0
  assert row['lts__t_bytes.sum']>0 and row['gpu__time_duration.sum']>0
 return True

def pair_idle(record,uuids,before_ns):
 assert record['required_s']>=10 and len(set(uuids))==2
 samples=record['samples'];assert len(samples)>=2
 assert all(set(row['processes'])==set(uuids) and not any(row['processes'].values()) for row in samples)
 stamps=[row['unix_ns'] for row in samples];assert all(b>a for a,b in zip(stamps,stamps[1:]))
 assert stamps[-1]<before_ns
 return dict(samples=len(samples),declared_required_s=record['required_s'],first_ns=stamps[0],last_ns=stamps[-1],
  scope='Both allocated UUIDs empty at recorded samples before launch. Source-bound configured idle guard; not continuous hardware isolation proof.')


def private_import(receipt,command,log,driver_digest):
 assert receipt['status']=='complete' and receipt['returncode']==0 and receipt['GPU_execution'] is False
 assert receipt['command']==list(map(str,command)) and receipt['private_driver_sha256']==driver_digest
 assert receipt['cleanup']['cleanup_complete'] is True and not receipt['cleanup']['remaining_live_pids']
 assert sha(log)==receipt['log_sha256']
 return dict(command=receipt['command'],log_sha256=receipt['log_sha256'],cleanup=receipt['cleanup'])

def review(parent,owner,declaration,*,closure_record=None):
 reader_digest=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()
 reviewer=module('R49_owned_parent_review',HERE/'parent_provenance.py')
 # Terminal admission and all strict parent/owner/source/reference/closed-monitor
 # checks execute before any new case read, without admitting parent module semantics.
 upstream=reviewer.review_provenance(parent,owner,JOB,declaration,'stock',closure_path=closure_record)
 assert upstream['status']=='terminal_parent_provenance_only_no_semantic_qualification'
 assert upstream['semantic_qualification_performed'] is False and upstream['actual_decoder_kernel_restriction_qualified'] is False
 parent=Path(parent).resolve();owner=Path(owner).resolve();root=parent.with_name(parent.name+'_prefill1K256')
 assert parent.parent==owner.parent==root.parent==REPO/'h200'
 contracts=reviewer.contracts;inputs=reviewer.retained.Inputs()
 archive=module('R49_physical_archive',PREP/'allocation_closeout_16473859/review.py')
 sealer=module('R49_physical_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py')
 seals=[];sealed={}
 def seal(path):
  proof,hashes=sealer.seal(Path(path).resolve(),archive);seals.append(proof);sealed.update(hashes)
 seal(root)
 decl=inputs.read(declaration);files=decl['numerical_files'];identity=decl['numerical_identity']
 session=inputs.read(root/'session.json');base_session=inputs.read(parent/'gpu1/session.json')
 assert session['slurm_job_id']==JOB and session['frozen_source_identity']==identity
 assert session['protocol']=='post_semantic_prefill1K256_v1' and session['source_parent']==str(parent)
 assert session['gpu_uuid']==base_session['gpu_uuid'] and session['allocated_uuids']==inputs.read(parent/'environment/allocated_visibility.json')['gpu_uuids']
 assert session['gpu_uuid']==session['allocated_uuids'][1] and len(set(session['allocated_uuids']))==2
 for key in ('workspace','python','cuda_home','frozen_source_root','frozen_source_identity','launch_cutoff','closeout_buffer_s','monitor_spool_protocol'):
  assert session[key]==base_session[key]
 driver=Path(declaration).resolve().parent.parent/'prefill1k.py';driver_digest=sha(driver)
 assert session['private_driver_sha256']==driver_digest==decl['orchestration_files']['prefill1k.py']
 cutoff=inputs.read(parent/'environment/slurm.json')['cutoff_unix_s']
 continuation=inputs.read(owner/'results/prefill_continuation.json')
 assert continuation['status']=='returned_pending_external_review' and continuation['returncode']==0
 assert continuation['cleanup']['cleanup_complete'] is True and not continuation['cleanup']['remaining_live_pids']
 assert Path(continuation['root'])==root
 outcome=inputs.read(root/'results/worker_outcome.json')
 assert outcome['status']=='prefill_physical_complete_pending_external_review' and outcome['thermal_block'] is None
 assert outcome['numerical_cleanup']['cleanup_complete'] is True
 guard=root/'environment/thermal'
 assert not inputs.read(guard/'initial.json')['thermal_active'] and not (guard/'blocked.json').exists()
 thermal=[json.loads(line) for line in inputs.data(guard/'samples.jsonl').splitlines()]
 assert thermal and all(r['gpu_uuid']==session['gpu_uuid'] and not r['thermal_active'] for r in thermal)
 journal=inputs.read(root/'results/publication_journal.json')
 for record in journal['records']:
  p=Path(record['root']);assert p.parent==root.parent and p.name.startswith(root.name+'_publisher_')
  seal(p);receipt=inputs.read(p/'results/publication.json')
  assert receipt['status']=='remote_verified_after_closed_publisher' and receipt['returncode']==0
  assert receipt['cleanup']['cleanup_complete'] and not receipt['cleanup']['remaining_live_pids']
  assert sha(p/'logs/publication.log')==receipt['log_sha256']
 bundle=Path(outcome['closed_publication_evidence']);assert bundle==root.with_name(root.name+'_publication_evidence')
 seal(bundle);evidence=inputs.read(bundle/'results/evidence.json')
 for row in evidence['files']:assert sha(bundle/row['copy'])==sha(row['original'])==row['sha256']
 sys.path.insert(0,str(REPO/'scripts'))
 from h200_priority_campaign import valid_tokens,strict_reference_record
 from h200_prefill_replay_review import qualify
 from h200_review_functional_pilots import prefix_coverage
 from h200_ncu_read import parse_csv,resolve_report
 prefix='P4a_prefill_c1024';cfg=root/'configs/qwen32b_graph_b1_c1024_t3.json'
 source=root/'runs'/(prefix+'_smoke')/'run.json';anchor=inputs.read(source);case=anchor['cases'][0]
 assert valid_tokens(anchor) and anchor['hardware']['uuid']==session['gpu_uuid'] and anchor['hardware']['sm_count']==132
 assert anchor['versions']==dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0')
 assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,1024,64)
 config=anchor['config'];assert config==inputs.read(cfg)
 assert config['precision']=='BF16' and config['seed']==20261013 and config['generated_tokens']==64
 assert config['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
 assert config['model_id']=='Qwen/Qwen2.5-32B-Instruct' and not config.get('decode_conditioning')
 assert config['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
 assert config['warmup_trials']==config['trials']==3
 assert anchor['engine_settings']['enforce_eager'] is False and not anchor['engine_settings']['enable_prefix_caching']
 hf=root/'results'/(prefix+'_smoke_hf.json');oracle=inputs.read(hf)
 assert strict_reference_record(oracle,sha(source)) and oracle['gpu_uuid']==session['gpu_uuid']
 assert oracle['static_cache_gate']['adapter_sha256']==files['scripts/software_decode_experiments.py']
 assert all(len(arm[phase])==3 for arm in (oracle,oracle['static_cache_gate']) for phase in ('warmups','trials'))
 def process(label,entry,command,output):
  proof=contracts.process_contract(root,session,files,JOB,cutoff,label,entry,command,output)
  record=inputs.read(root/'results/processes'/(label+'.json'))
  assert record['actual_loaded_driver_source_sha256']==driver_digest
  assert sha(root/'environment/source_snapshots'/(driver_digest+'.py'))==driver_digest
  return record,proof
 scripts=Path(session['frozen_source_root'])/'scripts';py=session['python']
 process(prefix+'_smoke','h200_prefill_resident.py',[py,scripts/'h200_prefill_resident.py','--config',cfg,'--gpu-uuid',session['gpu_uuid'],'--output',source.parent,'--acquisition','0','--pilot'],source.parent)
 process(prefix+'_smoke_hf','hf_full_reference.py',[py,scripts/'hf_full_reference.py','--source-run',source,'--gpu-uuid',session['gpu_uuid'],'--output',hf],hf)
 smoke=inputs.read(source.parent/'prefill_resident.json')
 assert smoke['status']=='complete' and smoke['protocol']=='resident_prefill_v2' and smoke['selected_condition_only'] is False
 assert set(smoke['conditions'])==set(CONDITIONS)
 for condition,arm in smoke['conditions'].items():
  assert arm['status']=='complete' and len(arm['warmups'])==len(arm['trials'])==3
  assert arm['budget']==(1024 if condition=='whole' else 256) and arm['whole']==(condition=='whole')
  for trial in arm['warmups']+arm['trials']:
   assert trial['output_ids']==case['trials'][0]['output_ids'] and trial['decode_iterations']==63 and trial['prefill_barrier']['passed']
   assert prefix_coverage(trial['prefill_and_first_token'],1024)
 recorded=inputs.read(root/'results/prefill_traffic.json');rows=recorded['records']
 assert complete_pairs(rows) and recorded['physical_comparison_complete'] is True
 results=[];pids=[];used_idle=[]
 idle_records=[(p,inputs.read(p)) for p in sorted((root/'results').glob('pair_idle_*.json'))]
 for row in rows:
  assert row['status']=='physical_capture_passed_pending_external_review' and row['gpu_uuid']==session['gpu_uuid'] and row['source_identity']==identity
  assert row['capture_history_protocol']==PROTOCOL and row['selected_condition_only'] is True and row['context']==1024
  a,c=row['acquisition'],row['condition'];label=prefix+'_a'+str(a)+'_'+c;output=root/'runs'/label
  command=counter_command(session,root,label,cfg,a,c)
  proc,proof=process(label,'h200_prefill_replay.py',command,output);assert row['producer']==proc
  before_ns=int(dt.datetime.fromisoformat(proc['started_utc']).timestamp()*1e9)
  candidates=[(p,r) for p,r in idle_records if r['samples'] and r['samples'][-1]['unix_ns']<before_ns]
  assert candidates
  idle_path,idle=max(candidates,key=lambda item:item[1]['samples'][-1]['unix_ns'])
  assert str(idle_path) not in used_idle;used_idle.append(str(idle_path))
  proof['allocated_pair_idle']=dict(path=str(idle_path),sha256=sha(idle_path),**pair_idle(idle,session['allocated_uuids'],before_ns))
  report=resolve_report(root/'profiles'/(label+'.ncu-rep'))
  assert Path(row['report'])==report and sha(report)==row['report_sha256']
  import_command=[Path(session['cuda_home'])/'bin/ncu','--import',report,'--page','raw','--print-units','base','--csv']
  imported=inputs.read(root/'results/processes'/(label+'_import.json'));log=root/'logs'/(label+'_import.log')
  imported_proof=private_import(imported,import_command,log,driver_digest)
  values=parse_csv(inputs.data(log).decode(),include_l2=True);assert values==row['ranges'] and positive_metrics(values)
  replay=qualify(output,anchor,c,session['gpu_uuid']);assert replay==row['replays'] and replay['passed']
  for replay_proof in replay['passes']:
   native=inputs.read(replay_proof['native']);manifest=inputs.read(replay_proof['manifest'])
   assert native['versions']==anchor['versions'] and valid_tokens(native,case['trials'][0]['output_ids'])
   assert native['prefill_protocol']['version']==PROTOCOL
   arm=manifest['conditions'][c]
   for trial in arm['warmups']+arm['trials']:
    p=trial['prefill_and_first_token'];assert prefix_coverage(p,1024)
    assert p['token_budget']==(1024 if c=='whole' else 256) and p['whole']==(c=='whole')
    assert trial['output_ids']==case['trials'][0]['output_ids'] and trial['decode_iterations']==63
  samples=[json.loads(line) for line in inputs.data(proc['monitor']['source']).splitlines()]
  clocks={k:dict(minimum=min(s[k] for s in samples),maximum=max(s[k] for s in samples)) for k in ('sm_clock_mhz','memory_clock_mhz')}
  pids.append(proc['pid']);results.append(dict(acquisition=a,condition=c,ranges=values,replay=replay,process=proof,CPU_import=imported_proof,raw_clocks=clocks))
 assert len(pids)==len(set(pids))==6
 inputs.unchanged();assert all(sha(path)==digest for path,digest in {**upstream['input_sha256'],**sealed}.items())
 assert sha(__file__)==reader_digest
 assert all(sha(REPO/name)==digest for name,digest in files.items())
 return dict(status='fresh1K_physical_prefill_totals_independently_reproduced',job_id=JOB,context=1024,gpu_uuid=session['gpu_uuid'],
  numerical_identity=identity,results=results,complete_physical_prefill_totals_reproduced=True,
  strict_reference=dict(source=str(source),source_sha256=sha(source),reference=str(hf),reference_sha256=sha(hf)),
  reviewer_sha256={**upstream['reviewer_sha256'],str(Path(__file__).resolve()):reader_digest},
  archives=seals,upstream_archives=upstream['archives'],terminal_accounting=upstream['terminal_accounting'],
  parent_semantic_qualification_performed=False,parent_semantic_qualification_required_for_independent_counters=False,
  input_sha256={**upstream['input_sha256'],**sealed,**inputs.hashes},inputs_unchanged=True,
  clean_TTFT_qualified=False,physical_HBM_bandwidth_GB_s=None,serving_qualified=False,primary_J_per_token=None,
  scope='Fresh C1024whole/chunk256 selected app-range physical DRAM/L2 totals. Three independent acquisitions per arm, all replay passes and full64dynamic/unchanged StaticCache retained. Cold means no KV/prefix reuse, not cold weights. No clean timing, achieved bandwidth, goodput, energy or crossUUID/source/history pooling.')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('parent','owner','declaration','output-root'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--closure-record',type=Path,help='Strictly archived terminal owner reconstruction, only if normal owner metadata is incomplete')
 a=p.parse_args();result=review(a.parent,a.owner,a.declaration,closure_record=a.closure_record)
 root=a.output_root.resolve();assert root.is_relative_to(PREP.resolve())
 for folder in ('results','analysis'):(root/folder).mkdir(parents=True,exist_ok=False)
 (root/'results/review.json').write_text(json.dumps(result,indent=2)+'\n')
 (root/'analysis/report.md').write_text('# Fresh1Kwhole/chunk256physical review\n\n'+result['scope']+'\n\nSee results/review.json for counter totals and exact independent evidence.\n')
 print(json.dumps({k:result[k] for k in ('status','job_id','context','gpu_uuid')}))
