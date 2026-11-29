"""Read completed placement captures; write an observer receipt outside run roots."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from h200_priority_campaign import strict_reference_record, valid_tokens, sm_grant_matches_case, case_conditioning_verified
from h200_review_native_model import verified_process
from shoreline_timeline import read


def verify(root, batch, context):
    root = root.resolve()
    inputs = {}

    def pin(path):
        path = Path(path)
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def load(path):
        return json.loads(pin(path).read_text())

    session = load(root / 'session.json')
    hf = load(root / 'results/resident_pilot_hf.json')
    assert (hf['batch'], hf['context'], hf['gpu_uuid']) == (batch, context, session['gpu_uuid'])
    source = pin(hf['source_run'])
    assert strict_reference_record(hf, inputs[str(source)])
    expected = hf['trials'][0]['output_ids']
    assert len(expected) == batch and all(len(tokens) == 64 for tokens in expected)
    provenances = {}

    def provenance(label, entry):
        if label not in provenances:
            result = verified_process(root, label, entry, session)
            for key in ('process','monitor','log','entry_snapshot','idle_check'):
                pin(result[key])
            provenances[label] = result

    provenance('resident_pilot_hf', 'hf_full_reference.py')
    adapter = pin(root / 'environment/source_snapshots' / (hf['static_cache_gate']['adapter_sha256'] + '.py'))
    assert inputs[str(adapter)] == hf['static_cache_gate']['adapter_sha256']
    prefix = f'resident_b{batch}_c{context}_a0_proof_'
    paths = sorted((root / 'results').glob(prefix + '*.json'))
    assert len(paths) == 7, 'all seven completed proof rows required'
    reuse_schedule = any('_proof_reused_pilot_' in p.name for p in paths)
    cases = []
    exports_checked = set()
    manifests_checked = set()
    for path in paths:
        row = load(path)
        assert row['pilot'] and row['qualified'] and row['placement_passed']
        assert row['gpu_uuid'] == session['gpu_uuid'] and row['source_identity'] == session['frozen_source_identity']
        assert (row['batch'], row['context']) == (batch, context)
        assert sm_grant_matches_case(row['stock'], row['fraction'], row['actual_sm_count'], row['physical_sm_count'])
        run = pin(row['run'])
        assert inputs[str(run)] == row['run_sha256']
        data = load(run)
        assert valid_tokens(data, expected) and data['cases'][0]['prompt_ids'] == hf['prompt_ids']
        assert row['conditioning_scope_verified'] and case_conditioning_verified(data, bool(row.get('conditioning')), 3)
        reuse = row.get('placement_reuse')
        if reuse:
            original_path = pin(root / 'results' / (reuse['original_case'] + '.json'))
            assert inputs[str(original_path)] == reuse['original_case_sha256']
            original = load(original_path)
            assert all(row[key] == value for key, value in original.items() if key != 'id')
            assert reuse['schedule'] == 'pilot_reuse_v1'
        label = row['producer_label']
        provenance(label, 'h200_resident_sweep.py')
        is_pilot = label.endswith('_pilot')
        if label not in manifests_checked:
            manifest = load(root / 'runs' / label / 'resident_sweep.json')
            assert manifest['status'] == 'complete'
            if is_pilot:
                assert manifest['condition_order'] == ['stock','green132','green40']
            elif reuse_schedule:
                assert manifest['condition_order'] == ['green112','green96','green80','green56']
                assert manifest['placement_schedule'] == 'pilot_reuse_v1'
                assert manifest['template_condition'] == 'green112'
                process = load(root / 'results/processes' / (label + '.json'))
                assert '--proof-remainder' in process['command']
                assert '--capture-range-end=repeat:4' in process['command']
            else:
                assert manifest['condition_order'] == ['stock','green132','green112','green96','green80','green56','green40']
            manifests_checked.add(label)
        databases = sorted((root / 'profiles').glob(label + '*.sqlite'))
        expected_databases = 3 if is_pilot else (4 if reuse_schedule else 7)
        assert len(databases) == expected_databases
        name = run.parent.name
        range_name = f'resident_{name}_ticks_4_6'
        matches = []
        for index, db in enumerate(databases):
            with sqlite3.connect('file:' + str(db) + '?mode=ro', uri=True) as connection:
                if connection.execute('SELECT count(*) FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL', (range_name,)).fetchone()[0]:
                    matches.append(db)
            export_label = label + f'_export{index}'
            if export_label not in exports_checked:
                export = load(root / 'results/processes' / (export_label + '.json'))
                assert export['status'] == 'complete' and export['exit_code'] == 0
                assert export['source_freeze_identity'] == session['frozen_source_identity']
                log = pin(root / 'logs' / (export_label + '.log'))
                assert inputs[str(log)] == export['log_sha256']
                exports_checked.add(export_label)
        assert len(matches) == 1
        timeline = read(pin(matches[0]), row['allocation']['green_context_id'] or 0, range_name)
        assert timeline['restriction_passed'] and timeline['windows'] == row['timeline']['windows']
        assert len(timeline['windows']) == 1
        window = timeline['windows'][0]
        assert window['launches'] > 0 and window['graph_kernel_count'] == 0
        cases.append({'case':name, 'SM_grant':row['actual_sm_count'], 'stock':row['stock'],
                      'kernel_launches':window['launches'], 'graph_kernels':window['graph_kernel_count'],
                      'green_context_ids':window['green_context_ids'], 'reused_pilot_capture':bool(reuse),
                      'producer':label})
    assert len({(c['stock'], c['SM_grant']) for c in cases}) == 7
    assert {c['SM_grant'] for c in cases} == {132,112,96,80,56,40}
    reused_count = sum(c['reused_pilot_capture'] for c in cases)
    assert reused_count in (0, 3)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in inputs.items())
    result = {'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'job_id':session['slurm_job_id'], 'batch':batch, 'context':context,
              'gpu_uuid':session['gpu_uuid'], 'NUM':session['frozen_source_identity'],
              'seven_actual_decoder_proofs_and_dual_HF_independently_reproduced':True,
              'pilot_reuse_schedule_GPU_validated':reused_count == 3,
              'cases':cases, 'input_sha256':inputs, 'all_inputs_unchanged':True,
              'scope':'Actual instrumented decoder context membership and available SM grants, plus exact full64 dual-HF gate. No occupancy, use of every granted SM, clean latency, complete timing curve, startup speedup, traffic, energy or serving claim.'}
    destination = Path(__file__).parent / 'results' / f'combined_placement_verification_{session["slurm_job_id"]}_{root.name}_b{batch}_c{context}.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'input_sha256'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--context', type=int, required=True)
    args = parser.parse_args()
    verify(args.root, args.batch, args.context)
