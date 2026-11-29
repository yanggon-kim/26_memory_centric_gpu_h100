"""Reconcile R18 physical counter ranges with pinned analytical model demand."""
import datetime,hashlib,json,shutil,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];sys.path.insert(0,str(R/'scripts'))
from shoreline_accounting import useful
U=P/'r18_traffic_logical_accounting_20261129';assert not U.exists()
inputs={}
def pin(p):
 p=Path(p).resolve();inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def load(p):return json.loads(pin(p).read_text())
old=load(P/'results/qwen32b_physical_logical_accounting.json');header=pin(old['model_headers']);assert inputs[str(header)]==old['model_headers_sha256'];h=load(header)
manifest=pin(old['model_download_manifest_source']);assert inputs[str(manifest)]==old['model_download_manifest_sha256']
reviewpath=pin(P/'short_traffic_review_16330883/results/independent_review.json');review=load(reviewpath)
assert review['job_id']=='16330883' and review['complete_acquisitions_independently_reproduced']==3 and review['strict_full64_dual_HF_and_actual_fullGraph_proof_passed']
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in review['input_sha256'].items()),'independent raw review input changed'
helper=pin(R/'scripts/shoreline_accounting.py');process=load(R/'h200/20261129_job16330883_priority/gpu1/results/processes/P2a_graph_b1_c4096_a0.json');assert inputs[str(helper)]==process['script_sha256']['shoreline_accounting.py']
rows=[]
for item in review['rows']:
 logical=None
 for replay in item['replay_receipts']:
  path=pin(replay['source_run']);assert inputs[str(path)]==replay['sha256'];native=load(path);cfg=native['config'];case=native['cases'][0]
  assert native['hardware']['uuid']==review['gpu_uuid'] and cfg['model_revision']==h['model_revision'] and cfg['config_sha256']==h['model_config_sha256']
  assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,4096,64)
  interval=load(path.parent/'selected_interval.json');assert interval['status']=='complete' and interval['ticks']==[4,5,6] and interval['timed_tokens']==3
  expected=case['trials'][0]['output_ids'];assert all(t['output_ids']==expected for t in case['trials'])
  assert [x['tick'] for x in interval['ledger']]==[4,5,6]
  for entry in interval['ledger']:assert entry['output_ids']==[expected[0][:entry['tick']+1]]
  ids={tick:[tokens[tick-1] for tokens in expected] for tick in (4,5,6)}
  value=useful(header,1,4096,input_tokens=ids)
  if logical is None:logical=value
  else:assert logical==value
 metric=next(iter(item['raw_physical_counter_ranges'].values()));reads=metric['dram__bytes_read.sum'];writes=metric['dram__bytes_write.sum'];flops=sum(t['useful_linear_flops']+t['useful_attention_flops'] for t in logical['ticks'])
 assert logical['classification']=='analytical-useful-input accounting' and logical['U_tick_sum']>0
 rows.append({'acquisition':item['acquisition'],'analytical_logical':logical,'physical_DRAM_read_bytes':reads,'physical_DRAM_write_bytes':writes,'physical_L2_requested_bytes':metric['lts__t_bytes.sum'],
  'analytical_useful_FLOPs':flops,'physical_read_over_logical_tick_sum':reads/logical['U_tick_sum'],'physical_read_over_logical_window_unique':reads/logical['U_window_unique'],
  'analytical_useful_FLOP_per_physical_DRAM_read_write_byte':flops/(reads+writes),'signed_read_minus_three_logical_weight_inputs_bytes':reads-3*logical['ticks'][0]['required_weight_bytes'],
  'residual_is_not_measured_KV_traffic':True,'clean_clock_gate_passed':item['clean_clock_original_gate_passed'],'clean_bandwidth_GB_s':None})
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in inputs.items())
(U/'results').mkdir(parents=True);(U/'analysis').mkdir();(U/'source_snapshot').mkdir();(U/'environment/model_headers').mkdir(parents=True);(U/'configs').mkdir()
shutil.copyfile(header,U/'environment/model_headers/qwen32b_v2.json');shutil.copyfile(manifest,U/'configs/qwen32b_smoke.download_manifest.json')
shutil.copyfile(helper,U/'source_snapshot/shoreline_accounting.py');shutil.copyfile(Path(__file__),U/'source_snapshot'/Path(__file__).name)
result={'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'classification':'CPU analytical reconciliation of separately measured physical traffic','new_GPU_execution':False,'job_id':'16330883','gpu_uuid':review['gpu_uuid'],'source_identity':review['NUM'],'model_revision':h['model_revision'],'rows':rows,'input_sha256':inputs,'independent_review':str(reviewpath),'independent_raw_review_inputs_unchanged':True,'raw_counter_archive_sha256':'51d2529fb5511f30a2d19c887afbdef2bef2c10a3990730f3f8f4ed2e07068a1',
 'scope':'Logical demand/FLOPs derive from pinned BF16 checkpoint headers and actual selected input IDs. They are not physical traffic or actual issued work. Aggregate near-one read/demand ratios do not prove address-level exactly-once access, weight/KV attribution or absence of reuse. No cross-UUID causal comparison, clean latency/BW, energy, SRAM or area conclusion.'}
(U/'results/accounting.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# R18 physical traffic and analytical useful demand','',result['scope'],'',f"GPU `{review['gpu_uuid']}`; three independent conditioned full-graph B1/C4096 counter ranges. Actual graph placement and strict full64 dual HF gates passed in the bound raw review. Clean clock gates failed; three-tick counter ranges differ from63-tick aggregate clean timing. Clean bandwidth remainsNA.",'','| Acquisition | DRAM read / logical tick sum | DRAM read / window-unique logical inputs | Analytical useful FLOP / physical R+W byte |','|---|---:|---:|---:|']
for row in rows:lines.append(f"| {row['acquisition']} | {row['physical_read_over_logical_tick_sum']:.9f} | {row['physical_read_over_logical_window_unique']:.9f} | {row['analytical_useful_FLOP_per_physical_DRAM_read_write_byte']:.9f} |")
l=rows[0]['analytical_logical'];lines+=['',f"Per-tick logical weight input is{l['ticks'][0]['required_weight_bytes']:,}bytes, with norms/biases and untied output head included. Three-tick logical main-input sum is{l['U_tick_sum']:,}bytes and window-unique demand{l['U_window_unique']:,}bytes. Useful operation counts include main linear and attention FLOPs; RoPE, scheduler metadata, padding and dynamic issued work remain omitted.",'','The physical totals are consistent with aggregate repeated weight-sized input demand. That agreement cannot identify individual addresses, decompose measured KV traffic or establish a compulsory-DRAM bound. L2 requested bytes are not a hit rate. Backend actual attention lengths are unavailable beyond the controlled barrier and token ledger; the pinned accounting formula is an analytical convention, not a newly queried backend measurement.','', 'Original files and all77raw-review inputs were rehashed read-only. Exact hashes are in `../results/accounting.json`; the raw current traffic archive remains separately verified. No original or archived run was modified.']
(U/'analysis/report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'unit':str(U),'new_GPU_execution':False,'physical_acquisitions':3,'rows':[{k:v for k,v in row.items() if k!='analytical_logical'} for row in rows]}))
