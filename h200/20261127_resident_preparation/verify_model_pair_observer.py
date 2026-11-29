"""Read-only paired model proof rederivation; write observer receipts only."""
import argparse,datetime as dt,hashlib,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];sys.path.insert(0,str(R/'scripts'))
from h200_priority_campaign import strict_reference_record,valid_tokens
from h200_review_native_model import verified_process,check_pair_trials

def verify(root):
 root=root.resolve();inputs={}
 def pin(path):
  path=Path(path).resolve();inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return path
 def load(path):return json.loads(pin(path).read_text())
 pair=load(root/'pair.json');assert pair['protocol']=='native_model_KV_long_context_functional_v2' and pair['context'] in (16384,32704)
 refpath=pin(pair['reference_run']);assert inputs[str(refpath)]==pair['reference_run_sha256'];ref=load(refpath);assert valid_tokens(ref)
 hfpath=pin(pair['strict_HF_reference']);assert inputs[str(hfpath)]==pair['strict_HF_reference_sha256'];assert strict_reference_record(load(hfpath),inputs[str(refpath)])
 runs=[];roles=[];identities=[]
 entry='h200_native_connector_capture.py' if pair.get('connector_attribution_protocol') else 'h200_native_model_pilot.py'
 for role in ('producer','consumer'):
  base=root/role;session=load(base/'session.json');run=load(base/'runs/model/run.json')
  assert run['status']=='native_model_functional_captured_pending_pair_review' and run['role']==role
  assert run['gpu_uuid']==session['gpu_uuid']==pair['roles'][role]['gpu_uuid']
  assert run['source_identity']==session['frozen_source_identity']
  proof=verified_process(base,'native_model_KV_functional',entry,session)
  for key in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[key])
  cleanup=load(base/'runs/model/cleanup.json');assert cleanup['status']=='complete' and cleanup['distributed_initialized_after'] is False
  assert run['model_KV_generated']==(role=='producer') and run['model_KV_injected_verified']==(role=='consumer')
  runs.append(run);identities.append(session['frozen_source_identity']);roles.append({'role':role,'gpu_uuid':session['gpu_uuid'],'provenance':proof})
 assert len(set(identities))==1 and len({r['gpu_uuid'] for r in roles})==2
 case=ref['cases'][0];assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,pair['context'],64)
 summaries=check_pair_trials(runs[0]['trials'],runs[1]['trials'],case['trials'][0]['output_ids'][0],case['prompt_ids'][0],pair)
 assert len(summaries)==12 and all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in inputs.items())
 out={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':pair['job_id'],'root':str(root),'source_identity':identities[0],'context':pair['context'],'status':'independently_reproduced_real_model_KV_functional_proof','paired_requests':12,'roles':roles,'request_summaries':summaries,'input_sha256':inputs,'original_inputs_unchanged':True,'new_GPU_execution':False,'qualified_clean_producer_penalty':None,'serving_qualified':False,'scope':'Exact source/HF/output, metadata/payload/host-pool/sampled-isolation and cleanup proof only. Serialized handoff and hashing are intrusive; no clean timing, worker capacity, goodput, physical link/HBM bytes or energy claim.'}
 target=P/'results'/('model_pair_verification_'+root.parent.name+'_'+root.name+'.json');target.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('roles','request_summaries','input_sha256')}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();verify(a.root)
