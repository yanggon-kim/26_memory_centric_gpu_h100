"""Seal completed R48 observer and independent-review outputs after publication."""
import json
from pathlib import Path
import subprocess
import sys
import archive_units as units


def main():
    contracts = units.module('side_contracts', units.PREP / 'eager_terminal_review_preparation_17041196/contracts.py')
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', units.JOB,
                                  '-o', 'JobIDRaw,State,ExitCode'], text=True)
    contracts.terminal(raw, units.JOB)
    publication_receipt = json.loads((units.HERE / 'results/publications/reviews.json').read_text())
    assert publication_receipt['status'] == 'completed' and publication_receipt['returncode'] == 0
    assert publication_receipt['cleanup_complete'] is True
    reader = units.module('side_archives', units.PREP / 'allocation_closeout_16473859/review.py')
    sealer = units.module('side_seals', units.PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    publication = units.module('side_publication', units.PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
    roots = [units.PREP / ('eager_terminal_review_17041196_' + arm) for arm in ('stock', 'green132', 'green112')]
    for root in roots:
        result = json.loads((root / 'results/review.json').read_text())
        assert result['status'] == 'terminal_functional_and_structural_kernel_review_complete_semantics_pending'
        assert result['inputs_unchanged'] is True
    roots += [units.PREP / 'allocation_observer_17041196', units.PREP / 'eager_live_warning_17041196']
    proofs = []
    for root in roots:
        assert not list((root / 'results').glob('archive_transfer_*.json')), 'exclusive first archive only'
        publication.run_tree([sys.executable, '-B', str(units.REPO / 'scripts/archive_h200_priority.py'),
            '--root', str(root), '--destination', '/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
            '--max-source-bytes', str(256 * 1024**2)],
            units.HERE / 'results/archive_processes' / (root.name + '.json'), timeout_s=600)
        proof, _ = sealer.seal(root, reader)
        proofs.append(proof)
        print(json.dumps({'root': proof['root'], 'sha256': proof['archive_sha256']}), flush=True)
    with (units.HERE / 'results/review_unit_archives.json').open('x') as stream:
        json.dump(proofs, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
