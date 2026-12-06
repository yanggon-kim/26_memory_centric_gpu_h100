"""Hash-check and present retained qualified curves; no GPU execution or pooled estimator."""
import datetime as dt
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
REVIEWS=('h200/20261127_job16233972_priority/gpu0/results/resident_curve_CPU_review.json',
 'h200/20261127_resident_preparation/resident16k_review_16372520/results/resident_curve_CPU_review.json')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def main():
 inputs={};cohorts=[]
 for name in REVIEWS:
  path=REPO/name;inputs[name]=sha(path);review=load(path)
  assert review['status']=='qualified' and review['qualified_timing_curve'] and review['complete_acquisition_set']
  assert review['independent_acquisitions']==3 and review['conditions_per_acquisition']==9 and review['timed_trials_per_condition']==10 and review['warmups_per_condition']==3
  assert review['batch']==1 and review['protocol']=='resident_eager_memory_settle_v3' and not review['case_gate_issues']
  bound={}
  for label in ('source_session','strict_HF_reference','curve'):
   source=Path(review[label]);source=source if source.is_absolute() else REPO/source
   assert source.is_relative_to(REPO) and sha(source)==review[label+'_sha256']
   inputs[str(source.relative_to(REPO))]=sha(source);bound[label]=source
  session=load(bound['source_session']);curve=load(bound['curve'])
  assert curve['engine']=='eager' and curve['batch']==1 and curve['context']==review['context']
  points=curve['points'];assert len(points)==6 and all(p['qualified'] for p in points)
  assert sorted(p['actual_sm_count'] for p in points)==[40,56,80,96,112,132]
  derived={}
  for tolerance in (.05,.1,.25):
   eligible=[p['actual_sm_count'] for p in points if max(p[k]['ci95'][1] for k in ('ratio','ratio_to_full_green'))<=1+tolerance]
   derived[str(tolerance)]=min(eligible) if eligible else None
   assert derived[str(tolerance)]==review['thresholds'][str(tolerance)]['smallest_tested_demonstrated_sm_count']
  cohorts.append(dict(context=review['context'],review=name,review_sha256=inputs[name],gpu_uuid=session['gpu_uuid'],numerical_identity=session.get('frozen_source_identity'),thresholds=derived,points=points,original_scope=review['scope']))
 for name,value in inputs.items():assert sha(REPO/name)==value,'retained input changed'
 record=dict(status='retained_qualified_curves_presented',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),GPU_execution=False,new_scientific_qualification=False,full_raw_gate_reaudit=False,cohorts=cohorts,input_sha256=inputs,scope='Retained qualified eager results only. Review/session/HF/curve bytes hash-checked; original raw source/output/placement/clock/isolation reviews remain the qualification evidence. No new bootstrap, cross-device pooling, optimized restriction or serving inference.')
 target=HERE/'results/curves.json'
 with target.open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
 text=['# Retained H200 eager SM curves','', 'The completed Qwen2.5-32B BF16 batch-one curves below are retained qualified results, using memory_settle_v3 and fixed full64 outputs. Optimized SM restriction remains blocked; these are explicitly eager fallback curves. Each context has three independent acquisitions, three warmups and ten timed trials per condition, including full-path controls. This handoff adds no GPU measurement or scientific coverage.','', '| Context | Smallest tested SMs within5% | Within10% | Within25% |','|---:|---:|---:|---:|']
 for cohort in cohorts:
  t=cohort['thresholds'];text.append(f"| {cohort['context']} | {t['0.05']} | {t['0.1']} | {t['0.25']} |")
 text += ['', 'Thresholds require the retained upper95% paired latency-ratio bounds to satisfy the tolerance against both stock full and full restricted-path controls. They are tested counts, with no interpolation or AMD input. Nonmonotonic observations are retained. The contexts use distinct device/source cohorts: no causal context ratio or cross-cohort pooling is claimed.']
 for cohort in cohorts:
  text+=['',f"## Context{cohort['context']}",'',f"Device: `{cohort['gpu_uuid']}`. Numerical source: `{cohort['numerical_identity']}`. [Original qualified review]("+str(REPO/cohort['review'])+').','', '| Actual SMs | ms/decode tick |95% CI| Decode tokens/s | Upper95% regression vs stock |','|---:|---:|---:|---:|---:|']
  for p in sorted(cohort['points'],key=lambda p:p['actual_sm_count'],reverse=True):
   lo,hi=p['latency_ms']['ci95'];text.append(f"|{p['actual_sm_count']}|{p['latency_ms']['value']:.4f}|{lo:.4f}–{hi:.4f}|{p['tokens_s']['value']:.3f}|{100*(p['ratio']['ci95'][1]-1):.3f}%|")
  text+=['', 'Latency is the stored median of acquisition medians; intervals use the stored acquisition-then-trial bootstrap. Ratio intervals use paired acquisition median ratios. Decode tokens/s is distinct from end-to-end serving goodput.']
 text+=['', '## Limits and next work','', 'Memory settling changes cache history and adds untimed overhead. These results do not qualify the optimized restricted route, ordinary TTFT, physical HBM bandwidth, primary energy, removable die area or loaded serving. The retained reviewers contain the exact placement, strict dual-HF, clocks, source and isolation scope; this handoff checks their declared input hashes rather than repeating the full raw audit.','', 'Current job16673999 targets the incomplete4K eager contention and16K optimized physical-prefill comparisons. Keep its queued source immutable. After terminal Slurm/archive verification, run the prepared pipeline_review_16673999 readers. Complete the current controls, then prioritize producer/connector timing and the dedicated-worker comparison with decoder latency separate from end-to-end goodput.','', 'Command: `/usr/bin/python3 -B h200/20261127_resident_preparation/nvidia_curve_handoff_16673999/summarize.py`. Output creation is exclusive; do not rerun over existing results. Observer evidence stays local while job16673999 is nonterminal, then is published at the safe boundary.','']
 (HERE/'analysis/report.md').write_text('\n'.join(text))
 print(json.dumps(dict(status=record['status'],contexts=[c['context'] for c in cohorts],thresholds=[c['thresholds'] for c in cohorts],GPU_execution=False)))
if __name__=='__main__':main()
