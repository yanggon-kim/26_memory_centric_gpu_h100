"""Summarize independently qualified R40 physical totals; never clean performance."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import statistics
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    review_path=HERE/'results/physical_review.json';review=load(review_path)
    failure_path=HERE/'results/model_failure_audit.json';failure=load(failure_path)
    assert review['complete_physical_prefill_totals_reproduced'] is True
    assert review['serialized_startup_verified'] is True and len(review['results'])==6
    assert failure['completed_target_trials']==0 and failure['performance_qualified'] is False
    records=[]
    for row in review['results']:
        assert len(row['ranges'])==1
        values=next(iter(row['ranges'].values()))
        read=int(values['dram__bytes_read.sum']);write=int(values['dram__bytes_write.sum'])
        records.append(dict(acquisition=row['acquisition'],condition=row['condition'],DRAM_read_bytes=read,
            DRAM_write_bytes=write,DRAM_total_bytes=read+write,L2_bytes=int(values['lts__t_bytes.sum'])))
    medians={condition:{key:statistics.median(r[key] for r in records if r['condition']==condition)
        for key in ('DRAM_read_bytes','DRAM_write_bytes','DRAM_total_bytes','L2_bytes')}
        for condition in ('whole','chunk1024')}
    pairs=[]
    for acquisition in range(3):
        arms={r['condition']:r for r in records if r['acquisition']==acquisition}
        assert set(arms)=={'whole','chunk1024'}
        pairs.append(dict(acquisition=acquisition,**{key:arms['chunk1024'][key]/arms['whole'][key]
            for key in ('DRAM_read_bytes','DRAM_write_bytes','DRAM_total_bytes','L2_bytes')}))
    out=dict(status='qualified_physical_totals_summary',job_id='16775102',context=8192,batch=1,
        gpu_uuid=review['gpu_uuid'],numerical_identity=review['numerical_identity'],
        capture_history_protocol=review['capture_history_protocol'],independent_acquisitions_per_arm=3,
        selected_scope='Complete8192-token cold input prefill plus first selected token; whole versus chunk1024',
        records=records,median_bytes=medians,paired_chunk_over_whole_ratios=pairs,
        evidence_sha256={str(p.relative_to(REPO)):sha(p) for p in (review_path,failure_path)},
        physical_totals_qualified=True,ordinary_TTFT_qualified=False,clean_latency_qualified=False,
        HBM_bandwidth_GB_s=None,serving_goodput=None,primary_J_per_token=None,
        scope='Distinct instrumented serialized startup cohort; retain clocks and do not pool historical chunk256/device/source/history cohorts.',
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    with (HERE/'results/physical_summary.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    lines=['# R40 H200 results: 8K physical prefill comparison and rejected model pilot','',
        'Three independent whole/chunk-1024 pairs passed strict full64 dual-HF, source/process, output/replay, serialization and archive review. '
        'The selected range covers the complete 8192-token cold input prefill plus its first selected token. '
        'This is physical DRAM/L2 traffic on one H200, not clean TTFT, achieved bandwidth, serving goodput or energy.','',
        'GPU: `'+review['gpu_uuid']+'`. Source identity: `'+review['numerical_identity']+'`. '
        'History: `'+review['capture_history_protocol']+'`. No pooling with historical whole/chunk-256 cohorts.','',
        '| Condition | Median DRAM read GB | Median DRAM write GB | Median DRAM total GB | Median L2 GB |',
        '|---|---:|---:|---:|---:|']
    for condition,v in medians.items():lines.append('| '+condition+' | '+' | '.join(f'{v[k]/1e9:.6f}' for k in ('DRAM_read_bytes','DRAM_write_bytes','DRAM_total_bytes','L2_bytes'))+' |')
    lines+=['','GB means decimal 10^9 bytes. Exact bytes and all three paired ratios: `results/physical_summary.json`.','',
        'Chunk/whole paired DRAM-total ratios: '+', '.join(f"{r['DRAM_total_bytes']:.6f}" for r in pairs)+'. '
        'Chunking at1024 increased selected-range DRAM traffic in this cohort. This does not establish a clean latency or serving penalty.','',
        'The stock16K model priming pilot initialized with `InprocClient`, then failed at `model_prefill_condition.py:44` '
        'because it required internal and external request IDs to be identical. Zero conditioning requests or target trials completed. '
        'Pinned vLLM source normally randomizes internal IDs and preserves external IDs in outputs; the actual return value was not logged. '
        'This is a helper failure, not a clock rejection. R39 timeout causality remains unresolved. '
        'Evidence: `results/model_failure_audit.json`, `results/request_id_source_inspection.json`, and the preserved raw log.','',
        'Bounded attempt: fresh full64 controls and model-before-NCU serialization; no automatic retry. '
        'Resume after publication with a versioned internal/external mapping repair that retains exact prompt/output/token/drain checks; '
        'continue producer/connector attribution and eligible full-GPU traffic. No clean timing, sustainable goodput or primary J/token claim.','',
        'Review: `results/physical_review.json`; serialization/log audit: `results/startup_audit.json`; '
        'model failure audit: `results/model_failure_audit.json`; terminal accounting and strict archives: '
        '`../allocation_closeout_16775102/results/partial_terminal_check.json`. '
        'Run roots are sealed and unchanged. Every333 canonical and28 private source file was preserved before repair.','']
    with (HERE/'analysis/terminal_report.md').open('x') as f:f.write('\n'.join(lines))
    print(json.dumps(dict(median_bytes=medians,paired_ratios=pairs)))

if __name__=='__main__':main()
