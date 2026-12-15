"""Paired physical traffic only; no timing denominator or pooled-device result."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = ROOT / 'results/review.json'
review = json.loads(source.read_text())
assert review['status'] == 'independent1K_physical_prefill_totals_reproduced'
assert review['complete_physical_prefill_totals_reproduced'] and review['budget'] == 1024
rows = []
for acquisition in range(3):
    arms = {r['condition']: next(iter(r['ranges'].values()))
            for r in review['results'] if r['acquisition'] == acquisition}
    assert set(arms) == {'whole', 'chunk1024'}
    whole, chunk = arms['whole'], arms['chunk1024']
    def dram(values):
        return values['dram__bytes_read.sum'] + values['dram__bytes_write.sum']
    rows.append(dict(acquisition=acquisition,
                     whole_DRAM_bytes=dram(whole), chunk_DRAM_bytes=dram(chunk),
                     DRAM_chunk_over_whole=dram(chunk) / dram(whole),
                     whole_L2_bytes=whole['lts__t_bytes.sum'],
                     chunk_L2_bytes=chunk['lts__t_bytes.sum'],
                     L2_chunk_over_whole=chunk['lts__t_bytes.sum'] / whole['lts__t_bytes.sum']))
data = dict(status='accepted_physical_one_step_control', context=1024, budget=1024,
            independent_pairs=3, gpu_uuid=review['gpu_uuid'], rows=rows,
            review_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            clean_TTFT=None, bandwidth_GB_s=None, serving_goodput=None, primary_J_per_token=None,
            scope='Selected complete prefill plus first selected token. Both policies execute one prefill step; '
                  'no cold-weight claim, multi-chunk speedup, clean-time inference or cross-device pooling.')
(ROOT / 'results/paired_traffic.json').write_text(json.dumps(data, indent=2) + '\n')
report = '# Accepted H200 C1024 whole/chunk1024 physical control\n\n'
report += ('Three fresh paired acquisitions passed independent source, exact full64 dual-HF, '
           'selected app-range replay, physical counters, process/monitor and strict archive gates. '
           'Both budgets execute one prefill step for the1024-token prompt.\n\n'
           '| Acquisition | Whole DRAM GB | Chunk DRAM GB | DRAM chunk/whole | L2 chunk/whole |\n'
           '|---:|---:|---:|---:|---:|\n')
for row in rows:
    report += (f"| {row['acquisition']} | {row['whole_DRAM_bytes']/1e9:.6f} | "
               f"{row['chunk_DRAM_bytes']/1e9:.6f} | {row['DRAM_chunk_over_whole']:.9f} | "
               f"{row['L2_chunk_over_whole']:.9f} |\n")
report += ('\nDRAM totals are nearly equal in this one-step control; retain the small measured differences. '
           'This is physical traffic for complete prefill plus its first selected token. It does not '
           'establish a multi-chunk advantage, clean TTFT, achieved bandwidth, serving goodput or energy. '
           'Profiler/event intrusion, observed inference JIT and sampled clock variability remain timing '
           'limitations. Cold means no KV/prefix reuse, not cold weights.\n\n'
           'The separate budget4096 comparison retained two pairs before NVCC rejected the host compiler '
           'in acquisition2 whole; it is incomplete and is not pooled into this accepted result. '
           'Raw proofs: results/review.json; paired derivation: results/paired_traffic.json.\n')
(ROOT / 'analysis/report.md').write_text(report)
print(json.dumps(data, indent=2))
