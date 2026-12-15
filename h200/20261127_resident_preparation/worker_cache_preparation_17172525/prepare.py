"""Pin optional worker-cache integration and the inactive component campaign."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    for path in HERE.rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
    log=HERE/'logs/CPU_v2.log';assert 'Ran 47 tests' in log.read_text() and '\nOK\n' in log.read_text()
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    assert len(actual)==353 and identity=='7f25c1bd412a3797312db9b7035281a1c1963086cb05e0fbbede160c25969750'
    replacements={'scripts/'+p.name:sha(p) for p in (HERE/'numerical').glob('*.py')}
    additions={'scripts/'+p.name:sha(p) for p in (HERE/'candidate').glob('*.py')}
    assert len(replacements)==2 and set(replacements)<=set(actual) and all(actual[p]!=d for p,d in replacements.items())
    assert len(additions)==5 and not set(additions)&set(actual)
    projected={**actual,**replacements,**additions};assert len(projected)==358
    proposal=dict(status='CPU_checked_inactive_worker_cache_and_consumer_cohort_proposal',observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        current_preserved_job='17172525',canonical_numerical_identity=identity,canonical_numerical_files=actual,
        canonical_numerical_changes=[],projected_replacements=replacements,candidate_additions=additions,
        projected_numerical_files=projected,projected_numerical_identity=hashlib.sha256(json.dumps(projected,sort_keys=True).encode()).hexdigest(),
        CPU_tests=47,CPU_log_sha256=sha(log),CPU_regression_before=sha(HERE/'logs/CPU_dangling_before.log'),
        cache_protocol='per_worker_node_local_flashinfer_v2',legacy_no_flag_environment_and_copy_unchanged=True,
        copied_artifacts='Only owned compilation caches with byte checks; no credentials, weights, KV/request state, outputs or correctness qualification',
        namespace_receipt_is_not_allocation_or_closure_proof=True,GPU_execution=False,activated=False,submitted=False,
        prerequisites=['Current recovery terminal closeout and independent GPU evidence before any source promotion',
            'Versioned two-H200 owner explicitly opts sessions into v2 and removes obsolete absolute-base fields',
            'Owner proves source compiler/model/publisher groups closed before every warm-cache copy',
            'Fresh same-allocation compiler preflight, full64dualHF/realKV/actual placement and thermal/deadline gates',
            'New prospective bounded component pilot before fixed3acquisition/10timed comparison',
            'Terminal/archive/placement/instrumentation/clock/isolation/drift review before performance admission'],
        full_campaign_scope_preserved=True,original_joint_clock_gate_changed=False,original_NVCC_failure_cause_resolved=False,
        actual_decoder_kernel_restriction_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None)
    (HERE/'results/source_proposal.json').write_text(json.dumps(proposal,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('# Inactive per-worker cache integration\n\n'
        'Forty-seven CPU tests passed, including legacy environment/copy equivalence, independent role/workspace namespaces, '
        'verified compiler-byte copying without HF credentials or stale namespace receipts, symlink/dangling receipt rejection, '
        'and the complete projected358-file source guards plus the consumer pilot/cohort tests. '
        'A retained failing CPU regression exposed dangling-receipt fallback; the current draft rejects it. '
        'No GPU execution, source promotion or extra job occurred. Canonical353/current job17172525 are unchanged.\n\n'
        'The optional v2session protocol derives FlashInfer base from each current node-local workspace. It overrides an inherited '
        'shared base only when explicitly enabled; sessions without the flag retain the old environment and cache-copy behavior. '
        'The copy helper conditionally preserves FlashInfer compilation bytes alongside the original four cache families, '
        'with existing ownership/symlink/4GiB/free-space/byte checks. The destination receives a fresh session binding. '
        'Namespace receipts do not prove allocation or closed writers; the owning coordinator must establish those separately.\n\n'
        'Two existing source files are proposed replacements and the five inactive consumer-component files are proposed additions. '
        'Private two-H200 owner, compiler-preflight and session integration, fresh same-allocation reference/realKV/placement proofs '
        'and a bounded on-device pilot remain required. The original NVCC root cause remains unresolved, and the current singleGPU '
        'recovery is unqualified while pending. This CPU proposal admits no decoder timing, producer penalty, loaded goodput or energy. '
        'All full-campaign requirements remain active.\n\n'
        'CPU command: `python3 -B -m unittest discover -s h200/20261127_resident_preparation/worker_cache_preparation_17172525 -p test_*.py -v`. '
        'Source hashes and resume prerequisites: results/source_proposal.json. Continue observing job17172525 every300seconds; '
        'do not promote this proposal while the queued or active job owns the current source epoch.\n')
    print(json.dumps({k:proposal[k] for k in ('status','CPU_tests','projected_numerical_identity','activated','submitted','GPU_execution')}))

if __name__=='__main__':main()
