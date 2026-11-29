"""Finalize the observer-owned native evidence unit exactly once before archive."""
import hashlib,json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];U=P/'native_service_review_16330883';G=R/'h200/20261129_job16330883_priority/gpu1'
d=json.loads((U/'results/clean_service_review_a3.json').read_text());proof=json.loads((U/'results/placement_review_3.json').read_text());assert d['qualified_curve_count']==10 and proof['placement_proofs_passed']==3
inputs={**proof['input_sha256'],**d['input_sha256']}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('verify_native_service_16330883.py','review_native_service_16330883.py','write_native_service_report_16330883.py'):
 src=P/name;dest=U/'source_snapshot'/name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
for label in [p['label'] for p in d['processes']]+[p['label'] for p in proof['rows']]:
 runpath=G/'runs'/label/'run.json';run=json.loads(runpath.read_text());process=json.loads((G/'results/processes'/(label+'.json')).read_text())
 for key in ('actual_loaded_supervisor_source_sha256','actual_loaded_driver_source_sha256'):
  if process.get(key):
   src=G/'environment/source_snapshots'/(process[key]+'.py');assert sha(src)==process[key];inputs[str(src)]=process[key]
 for name,digest in run['source_sha256'].items():
  src=G/'environment/source_snapshots'/(digest+'.py');assert sha(src)==digest;inputs[str(src)]=digest
 for c in run['cases']:
  for kind in ('ptx','sass'):
   if c.get(kind):
    src=runpath.parent/c[kind]['path'];assert sha(src)==c[kind]['sha256'];inputs[str(src)]=c[kind]['sha256']
receipts=[]
for name,digest in inputs.items():
 src=Path(name).resolve();assert src.is_relative_to(R) and sha(src)==digest,name
 if src.is_relative_to(U):continue
 dest=U/'evidence'/src.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(src,dest);assert sha(src)==sha(dest)==digest
 receipts.append({'original':str(src),'copy':str(dest.relative_to(U)),'sha256':digest,'bytes':dest.stat().st_size})
(U/'results/evidence_copy_receipt.json').write_text(json.dumps({'source_and_copy_hashes_verified':True,'inputs':receipts,'scope':'Original closed inputs copied after terminal Slurm verification. No original measurement modified.'},indent=2)+'\n')
(U/'analysis').mkdir(exist_ok=True)
lines=['# H200 R18 native service at 132 / 112 / 96 SMs','','All ten native conditions qualified across three independent acquisitions and ten timed trials per count. Actual NSYS transfer-kernel contexts and driver grants passed at all three counts; observed SM-ID cardinalities were132,112,96. Source, UUID, sampled isolation, correctness and pooled five-percent clock gates passed. All observed timed clocks were1980MHz SM and3201MHz memory.','','| Pattern | SMs | Event ms / launch (95% CI) | Ratio to full (95% CI) | Useful payload GB/s (95% CI) |','|---|---:|---|---|---|']
fmt=lambda x:'NA' if x is None else f"{x['value']:.6g} [{x['ci95'][0]:.6g}, {x['ci95'][1]:.6g}]"
for c in d['curves']:
 for p in c['points']:lines.append(f"| {c['condition']} | {p['actual_sm_count']} | {fmt(p['event_ms'])} | {fmt(p['latency_ratio_to_full'])} | {fmt(p['useful_payload_GB_s'])} |")
lines+=['','The producer uses three warmups per case and its existing compact pattern set (`--pilot`), with all ten timed trials retained. Event times are per launch after dividing each trial by its recorded repetition count. Confidence intervals resample acquisitions and then trials; ratio estimates pair acquisition IDs. Measurement Python/NumPy2.2.6 was used, recorded in the review.','','Useful payload is the native algorithm’s requested bytes, not measured physical HBM traffic. FP32 FMA and one-chain pointer controls do not measure BF16 decoder compute or memory latency of a transformer. No automatic transfer to decoder service, energy, area, or the original-device eager SM threshold is claimed. Chosen counts bracket the retained5% threshold but that threshold is not re-established on this UUID.','','The current same-board optimized decoder traffic captures have failed clean clock envelopes and a three-tick/63-tick timing-scope mismatch. This qualified native comparison does not repair those decoder joins. Native physical counter joins and any retuning intervention remain unresolved.','','Job16330883 was PREEMPTED at15:24:19UTC after3628seconds. All nine service producers and their process sidecars finished before termination; the final independent CPU qualification ran afterward. The queued serving continuation never started.','','Reproduce before altering archived inputs:','```sh',"CUDA_VISIBLE_DEVICES='' /storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python -B h200/20261127_resident_preparation/review_native_service_16330883.py --acquisitions 3",'```','','Exact commands are preserved in each copied task, outer supervisor and inner process record. Original/copy hashes and raw NSYS/SQLite, monitors, logs, source snapshots and PTX are preserved in `results/evidence_copy_receipt.json`. Archive this closed unit only after checkpoint publication; never rerun a writer into it afterward.']
(U/'analysis/report.md').write_text('\n'.join(lines)+'\n')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(9,6.5),sharex=True)
for ax,name in zip(axes.flat,('stream_512mib','stride17_512mib','gather_512mib','paged128_512mib')):
 c=next(c for c in d['curves'] if c['condition']==name);points=sorted(c['points'],key=lambda p:p['actual_sm_count']);x=[p['actual_sm_count'] for p in points];y=[p['useful_payload_GB_s']['value'] for p in points];lower=[v-p['useful_payload_GB_s']['ci95'][0] for v,p in zip(y,points)];upper=[p['useful_payload_GB_s']['ci95'][1]-v for v,p in zip(y,points)]
 ax.errorbar(x,y,yerr=[lower,upper],fmt='o-',capsize=3);ax.set_title(name);ax.set_xticks(x);ax.set_ylabel('Useful payload GB/s');ax.grid(alpha=.25)
for ax in axes[-1]:ax.set_xlabel('Actual native SM grant')
fig.suptitle('H200 native service: 3 acquisitions × 10 trials per point')
fig.text(.5,.012,'Useful bytes are not physical HBM bytes; no automatic decoder prediction.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.035,1,.95));fig.savefig(U/'analysis/native_service_512mib.png',dpi=170);plt.close(fig)
print(json.dumps({'qualified_conditions':10,'copied_inputs':len(receipts),'copied_bytes':sum(r['bytes'] for r in receipts),'report':str(U/'analysis/report.md')}))
