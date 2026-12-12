"""R48 terminal-only seals; parent run inputs must already be closed."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = '17041196'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    contracts = module('r48_contracts', PREP / 'eager_terminal_review_preparation_17041196/contracts.py')
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    contracts.terminal(raw, JOB)
    try:
        os.kill(876529, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError('five-minute watcher must stop before its archive')
    parents = list((REPO / 'h200').glob('*_job' + JOB + '_native_functional_c4096_eagerref_finite_eager_workers'))
    assert len(parents) == 1
    parent = parents[0]
    owner = parent.with_name(parent.name.split('_native_functional_')[0] + '_eager_owner')
    outcome = json.loads((owner / 'results/outcome.json').read_text())
    assert all(k in outcome for k in ('publication_evidence', 'closed_publisher_roots', 'final_publication_root')), 'incomplete owner needs separately preserved recovery'
    closed = module('r48_closed_publishers', PREP / 'eager_owner_recovery_preparation_17041196/recover_owner.py')
    records, hashes, receipts = closed.collect_closed(owner, json.loads((owner / 'results/publication_journal.json').read_text()))
    assert records
    bundle = Path(outcome['publication_evidence']).resolve()
    assert bundle == owner.with_name(owner.name + '_publication_evidence')
    source = PREP / 'source_epoch_preservation_b4fa_17041196'
    preserved = json.loads((source / 'results/preservation.json').read_text())
    assert preserved['status'] == 'exact_declared_sources_preserved_after_terminal_parent'
    assert preserved['job_id'] == JOB and preserved['numerical_files'] == 342 and preserved['private_files'] == 3
    reader = module('r48_archives', PREP / 'allocation_closeout_16473859/review.py')
    sealer = module('r48_seals', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    publication = module('r48_publication', PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
    initial, _ = sealer.seal(parent, reader)
    roots = [owner, bundle] + [Path(r['root']) for r in records]
    roots += [parent.with_name(parent.name.split('_native_functional_')[0] + '_locality_stage'),
              source, PREP / 'queue_watch_17041196']
    assert len(set(roots)) == len(roots)
    proofs = [initial]
    for root in roots:
        if not list((root / 'results').glob('archive_transfer_*.json')):
            publication.run_tree([sys.executable, '-B', str(REPO / 'scripts/archive_h200_priority.py'),
                '--root', str(root), '--destination', '/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
                '--max-source-bytes', str(256 * 1024**2)],
                HERE / 'results/archive_processes' / (root.name + '.json'), timeout_s=600)
        proof, _ = sealer.seal(root, reader)
        proofs.append(proof)
        print(json.dumps({'root': proof['root'], 'sha256': proof['archive_sha256']}), flush=True)
    assert all(contracts.sha(path) == digest for path, digest in hashes.items())
    destination = HERE / 'results/terminal_unit_archives.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump({'job_id': JOB, 'accounting': raw, 'proofs': proofs,
                   'publisher_statuses': [r['status'] for r in receipts],
                   'scope': 'Strict administrative seals only; no measurement qualification.'}, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
