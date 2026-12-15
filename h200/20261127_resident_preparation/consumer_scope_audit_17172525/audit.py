"""Read-only retained timestamp/source audit; no timing or GPU-restriction admission."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    for name in ('results','analysis','sources'):(HERE/name).mkdir(exist_ok=True)
    assert not (HERE/'results/audit.json').exists()
    hashes={}
    def read(path,expected=None):
        path=Path(path);digest=sha(path)
        if expected is not None:assert digest==expected
        hashes[str(path)]=digest
        return json.loads(path.read_text())
    review=read(PREP/'reader_repair_17093091/results/corrected_pilot_review.json',
        'bf82f9c09d54b891328a860169e5c6ab1d92395fe2f20b74e60503fb146a0aa2')
    assert review['status']=='pilot_artifact_checks_passed_runtime_only'
    assert review['capture_complete_and_correct'] and review['inputs_unchanged']
    assert not review['clock_envelopes_passed'] and not review['clean_timing_qualified']
    engine=Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/lib/python3.10/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_engine.py')
    expected='bcbb73c586bc82d51c84e89e6b0dca9dc2354fa7a48856c1ae3a9f7dc45fd17a'
    assert sha(engine)==expected
    hashes[str(engine)]=expected
    source=engine.read_bytes();(HERE/'sources/p2p_nccl_engine.py').write_bytes(source)
    tree=ast.parse(source)
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='P2pNcclEngine')
    functions={n.name:n for n in klass.body if isinstance(n,ast.FunctionDef)}
    send=ast.unparse(functions['send']);sync=ast.unparse(functions['send_sync'])
    assert 'stream.synchronize()' in send and send.index('ncclSend(')<send.index('stream.synchronize()')
    assert sync.index('self.send(')<sync.index('self.have_sent_tensor_id(')
    probe=PREP/'source_epoch_preservation_aa7f_17093091/numerical/scripts/h200_native_transport_probe.py'
    hashes[str(probe)]=sha(probe)
    predicate=next(n for n in ast.parse(probe.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='all_native_sends_completed')
    assert ast.unparse(predicate).endswith('return set(identifiers).issubset(engine.send_request_id_to_tensor_ids.get(rid, set()))')
    rows=[]
    for arm in ('green132','green112'):
        evidence={r['role']:r for r in review['rows'] if r['arm']==arm}
        assert set(evidence)=={'producer','consumer'}
        assert evidence['consumer']['clock']['passed'] and not evidence['producer']['clock']['passed']
        runs={role:read(row['run'],row['run_sha256']) for role,row in evidence.items()}
        producers={r['request_id']:r for r in runs['producer']['trials']}
        assert len(producers)==len(runs['producer']['trials'])==12
        for consumer in runs['consumer']['trials']:
            if consumer['warmup']:continue
            producer=producers[consumer['request_id']]
            assert not producer['warmup'] and producer['trial']==consumer['trial'] and producer['document_index']==consumer['document_index']
            steps=consumer['calibration']['steps']
            assert len(steps)==63 and steps[0]['phase']=='handoff_first_query'
            assert all(s['phase']=='post_prompt_decode' for s in steps[1:])
            complete=producer['all_native_sends_observed_unix_ns']
            assert type(complete) is int and complete>0
            rows.append(dict(arm=arm,trial=consumer['trial'],document_index=consumer['document_index'],
                request_id=consumer['request_id'],producer_send_completion_observed_unix_ns=complete,
                first_consumer_return_unix_ns=steps[0]['end_unix_ns'],post_prompt_start_unix_ns=steps[1]['start_unix_ns'],
                observed_completion_before_post_prompt=complete<=steps[1]['start_unix_ns'],
                completion_to_post_prompt_gap_ns=steps[1]['start_unix_ns']-complete,
                retained_consumer_original_clock_passed=True,retained_producer_original_clock_passed=False))
    assert len(rows)==12
    assert all(sha(p)==h for p,h in hashes.items())
    result=dict(status='retained_timestamp_and_transport_source_audit_only',
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_job='17093091',
        all12_send_completions_observed_before_post_prompt=all(r['observed_completion_before_post_prompt'] for r in rows),
        source_send_synchronizes_before_completion_metadata=True,rows=rows,input_sha256=hashes,inputs_unchanged=True,
        original_clock_rejection_changed=False,GPU_execution=False,clean_timing_qualified=False,
        actual_decoder_kernel_restriction_qualified=False,performance_qualified=False,serving_qualified=False,
        decoder_GPU_event_ms=None,end_to_end_goodput=None,primary_J_per_token=None,
        scope='Retained pilot has one acquisition with three timed repetitions per document. Timestamp/source join diagnoses a possible future consumer-only post-prompt host-call scope. It does not qualify new timings, three-acquisition statistics, timed kernel coverage, producer penalty, TTFT, goodput or energy. Any future scope needs prospective declaration, bounded on-device pilot and unchanged applicable source/output/isolation/clock/repetition gates.')
    (HERE/'results/audit.json').write_text(json.dumps(result,indent=2)+'\n')
    gaps=[r['completion_to_post_prompt_gap_ns']/1e6 for r in rows]
    (HERE/'analysis/report.md').write_text('# Retained consumer post-prompt scope audit\n\n'
        'All12 timed requests recorded producer send completion before the first consumer step returned and before the next62 post-prompt decode calls. The gap to the second call ranges '+str(min(gaps))+'–'+str(max(gaps))+'ms. The exact pinned native transport source synchronizes its send stream before adding send-completion metadata. Original consumer clock checks passed; original producer checks failed.\n\n'
        'This timestamp/source diagnosis leaves the original rejected joint pilot unchanged. It is not a clean decoder timing, performance ratio, timed-kernel restriction proof, producer penalty or deployment result; the pilot has only one acquisition and3timed repetitions per document. It motivates prospectively testing consumer post-prompt host-call latency separately, while preserving producer clocks and leaving joint TTFT/goodput unqualified. A future bounded pilot must prove the same post-transfer isolation and original applicable clock/correctness/source/placement gates before a separate3acquisition/10trial comparison. Exact inputs and timestamps: results/audit.json. No current job or numerical source changed.\n')
    print(json.dumps({k:result[k] for k in ['status','all12_send_completions_observed_before_post_prompt','original_clock_rejection_changed','GPU_execution','clean_timing_qualified']}))

if __name__=='__main__':main()
