"""Seal the terminal zero-capture attempt, after every publisher closed."""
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
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17123781',
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True)
    rows = [line.split('|') for line in raw.splitlines() if line.strip()]
    assert {r[0] for r in rows} == {'17123781', '17123781.batch', '17123781.extern', '17123781.0'}
    assert len(rows) == 4 and all(r[1:] == ['COMPLETED', '0:0'] for r in rows)
    pub = json.loads((PREP / 'closeout_publication_17123781/results/closeout.json').read_text())
    assert pub['status'] == 'completed' and pub['returncode'] == 0
    assert pub['cleanup_complete'] and not pub['remaining_pids']
    assert not Path('/proc/1485437').exists(), 'queue watcher still live'
    for folder in ['results', 'environment', 'analysis']:
        (HERE / folder).mkdir(exist_ok=True)
    (HERE / 'environment/accounting.txt').write_text(raw)
    archive = module('r52_archive', REPO / 'scripts/archive_h200_priority.py')
    sealer = module('r52_exact', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    checker = module('r52_reader', PREP / 'allocation_closeout_16473859/review.py')
    parent = REPO / 'h200/20261214_job17123781_prefill1K_controls'
    roots = [parent, parent.with_name(parent.name + '_publication_evidence')]
    roots += sorted(parent.parent.glob(parent.name + '_publisher_*'))
    for budget in [1024, 4096]:
        case = parent.with_name(parent.name + '_budget' + str(budget))
        roots += [case, case.with_name(case.name + '_publication_evidence')]
        roots += sorted(case.parent.glob(case.name + '_publisher_*'))
    roots += [REPO / 'h200/20261214_job17123781_locality_stage']
    roots += [PREP / name for name in ['allocation_closeout_17123781', 'allocation_observer_17123781',
                                      'queue_watch_17123781', 'closeout_publication_17123781']]
    assert len(roots) == len(set(roots)) == 15
    for root in roots:
        assert root.is_dir()
        path = root / 'results/publication.json'
        if path.exists():
            value = json.loads(path.read_text())
            assert value['status'] == 'remote_verified_after_closed_publisher' and value['returncode'] == 0
            assert value['cleanup']['cleanup_complete'] and not value['cleanup']['remaining_live_pids']
    proofs = []
    for root in roots:
        if not list((root / 'results').glob('archive_transfer_*.json')):
            archive.archive(root, Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives'), 2 * 1024**3)
        proof, hashes = sealer.seal(root.resolve(), checker)
        proofs.append(proof)
        (HERE / 'results/archives.json').write_text(json.dumps(dict(count=len(proofs), proofs=proofs), indent=2) + '\n')
        print(json.dumps(dict(sealed=str(root.relative_to(REPO)), members=proof['members_verified'])), flush=True)
    (HERE / 'analysis/report.md').write_text('# Terminal R52 evidence seals\n\nAll15 closed run, publisher and observer roots passed destination SHA, every-member checks and exact live-tree equality after terminal Slurm accounting. No physical measurements completed. Never checkpoint or mutate these sealed inputs again.\n')


if __name__ == '__main__':
    main()
