"""Strict terminal seals; never checkpoint a sealed input again."""
import importlib.util
import json
from pathlib import Path
import traceback

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    terminal = json.loads((PREP / 'allocation_closeout_17093091/results/terminal_accounting.json').read_text())
    assert terminal['all_four_rows_terminal'] and terminal['job_id'] == '17093091'
    publication = json.loads((PREP / 'closeout_publication_17093091/results/closeout.json').read_text())
    assert publication['status'] == 'completed' and publication['cleanup_complete'] and not publication['remaining_pids']
    archive = module('terminal_seal_archive', REPO / 'scripts/archive_h200_priority.py')
    sealer = module('terminal_seal_exact', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
    checker = module('terminal_seal_reader', PREP / 'allocation_closeout_16473859/review.py')
    names = ['terminal_archive_preparation_17093091', 'review_execution_17093091',
             'source_epoch_preservation_aa7f_17093091', 'reader_repair_17093091',
             'reader_repair_publication_17093091', 'allocation_observer_17093091',
             'allocation_observer_publication_17093091', 'queue_watch_17093091',
             'closeout_publication_17093091']
    names += ['eager_terminal_review_17093091_' + arm for arm in ('stock', 'green132', 'green112')]
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'analysis').mkdir(exist_ok=True)
    proofs = []
    try:
        for name in names:
            root = PREP / name
            assert not list((root / 'results').glob('archive_transfer_*.json')), 'already sealed input: ' + name
            archive.archive(root, Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives'), 2 * 1024**3)
            proof, hashes = sealer.seal(root.resolve(), checker)
            proofs.append(proof)
            (HERE / 'results/seals.json').write_text(json.dumps({'count': len(proofs), 'proofs': proofs}, indent=2) + '\n')
            print(json.dumps({'sealed': str(root.relative_to(REPO)), 'members': proof['members_verified']}), flush=True)
    except BaseException as error:
        (HERE / 'results/failure.json').write_text(json.dumps({'error': repr(error), 'traceback': traceback.format_exc(), 'completed': len(proofs)}, indent=2) + '\n')
        raise
    (HERE / 'analysis/report.md').write_text('# Terminal source/review/observer seals\n\nAll listed roots passed destination SHA, every-member checks and exact live-tree equality after their writers and publishers closed. Closed run-owner and pilot proofs are retained separately. Do not checkpoint these inputs again. No scientific qualification follows from archive success.\n')


if __name__ == '__main__':
    main()
