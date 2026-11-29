"""CPU rederive individual B32 reference gate reasons; no original modifications."""
import datetime,hashlib,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];sys.path.insert(0,str(R/'scripts'))
from software_decode_experiments import digest
source_root=R/'h200/20261129_job16330883_priority/gpu0';inputs={}
def load(path):
 path=Path(path).resolve();inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return json.loads(path.read_text())
rows=[]
for name in ('resident_pilot_hf.json','B32_deterministic_HF_reference.json'):
 d=load(source_root/'results'/name);source=load(d['source_run']);assert inputs[str(Path(d['source_run']).resolve())]==d['source_sha256']
 case=source['cases'][0];assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(32,4096,64)
 dynamic=d['warmups']+d['trials'];static=d['static_cache_gate']['warmups']+d['static_cache_gate']['trials'];assert len(dynamic)==len(static)==6
 for t in dynamic+static:
  ids=t['output_ids'];assert len(ids)==32 and all(len(a)==64 for a in ids) and digest(ids)==t['output_sha256']
 reference=d['trials'][0]['output_ids'];cache_ok=all(t['cache_length']==4159 for t in static)
 match_dynamic=all(t['output_ids']==reference for t in static);match_source=all(t['output_ids']==v['output_ids'] for t in static for v in case['trials'])
 assert cache_ok and match_dynamic==all(t['matches_dynamic_reference'] for t in static) and match_source==all(t['matches_source'] for t in static)
 passed=cache_ok and match_dynamic and match_source;assert passed==d['static_cache_gate']['passed']
 rows.append({'artifact':name,'status':d['status'],'dynamic_outputs_internally_identical':len({digest(t['output_ids']) for t in dynamic})==1,
  'static_outputs_internally_identical':len({digest(t['output_ids']) for t in static})==1,'all_six_static_match_dynamic_reference':match_dynamic,'all_static_cache_lengths_correct':cache_ok,
  'all_static_match_vLLM_source':match_source,'strict_StaticCache_gate_passed':passed,'source_difference_count_trial0':d['source_comparisons'][0]['difference_count'],
  'first_difference_score_diagnostic':d['first_difference_score_diagnostic']})
deterministic=rows[1];assert deterministic['all_six_static_match_dynamic_reference'] and deterministic['dynamic_outputs_internally_identical'] and deterministic['static_outputs_internally_identical'] and not deterministic['all_static_match_vLLM_source']
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
out={'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'job_id':'16330883','rows':rows,'input_sha256':inputs,'original_inputs_unchanged':True,'new_GPU_execution':False,'B32_qualified':False,
 'interpretation':'Deterministic HF repaired internal repeatability and Dynamic/StaticCache agreement for this diagnostic. Both still differ from vLLM. The strict StaticCache gate fails its matches_source conjunct, not cache length or Dynamic/StaticCache equality. First retained scored HF disagreement is an exact BF16 tie with scored IDs matching the HF reference; vLLM raw logits are unavailable, so tie-breaking as the causal mechanism remains unproved. No default reference promotion, tolerance, token substitution or timing claim.'}
(P/'results/B32_reference_component_refinement_16330883.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('rows','input_sha256')}))
for row in rows:print(json.dumps({k:v for k,v in row.items() if k!='first_difference_score_diagnostic'}))
