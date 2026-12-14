"""Seal closed owner evidence after authoritative terminal accounting."""
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17093091',
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    rows = [line.split('|') for line in raw.splitlines() if line.strip()]
    assert {r[0] for r in rows} == {'17093091', '17093091.batch', '17093091.extern', '17093091.0'}
    assert all(r[1:] == ['COMPLETED', '0:0'] for r in rows)
    for folder in ('results', 'environment', 'analysis'):
        (HERE / folder).mkdir(exist_ok=True)
    (HERE / 'environment/accounting.txt').write_text(raw)
    archive = module('terminal_archive_impl', REPO / 'scripts/archive_h200_priority.py')
    sealer = module('terminal_exact_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    reader = module('terminal_archive_reader', PREP / 'allocation_closeout_16473859/review.py')
    owner = REPO / 'h200/20261213_job17093091_eager_owner'
    roots = [owner, owner.with_name(owner.name + '_publication_evidence')]
    roots += sorted(owner.parent.glob(owner.name + '_publisher_*'))
    roots += [REPO / 'h200/20261213_job17093091_locality_stage']
    parent = REPO / 'h200/20261213_job17093091_native_functional_c4096_eagerref_finite_eager_workers'
    roots += [parent]
    for root in roots:
        assert root.is_dir()
        for path in root.glob('results/publication.json'):
            value = json.loads(path.read_text())
            assert value['status'] == 'remote_verified_after_closed_publisher' and value['returncode'] == 0
            assert value['cleanup']['cleanup_complete'] and not value['cleanup']['remaining_live_pids']
    proofs = []
    for root in roots:
        receipts = list((root / 'results').glob('archive_transfer_*.json'))
        if not receipts:
            archive.archive(root, Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives'), 2 * 1024**3)
        proof, hashes = sealer.seal(root.resolve(), reader)
        proofs.append(proof)
        (HERE / 'results/archives.json').write_text(json.dumps({'proofs': proofs, 'count': len(proofs)}, indent=2) + '\n')
        print(json.dumps({'sealed': str(root.relative_to(REPO)), 'members': proof['members_verified']}), flush=True)
    (HERE / 'analysis/report.md').write_text('# Closed functional-owner evidence\n\nAll listed roots passed destination checksum, every-member and exact live-tree verification after all four Slurm rows completed. Original archive-handoff receipts point to the parent and are not treated as standalone seals. Pilot and observer/reviewer roots require their own closeout after publication. No performance qualification follows from archival success.\n')


if __name__ == '__main__':
    main()
