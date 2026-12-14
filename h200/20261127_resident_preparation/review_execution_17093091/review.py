"""Run the registered353-file terminal reader without mutating closed inputs."""
import importlib.util
import json
from pathlib import Path
import traceback

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def main():
    path = PREP / 'clean_terminal_preparation_17073275/review_functional.py'
    spec = importlib.util.spec_from_file_location('registered_353_terminal_review', path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    for arm in ('stock', 'green132', 'green112'):
        output = PREP / ('eager_terminal_review_17093091_' + arm)
        assert not output.exists()
        try:
            result = reader.review(
                REPO / 'h200/20261213_job17093091_native_functional_c4096_eagerref_finite_eager_workers',
                REPO / 'h200/20261213_job17093091_eager_owner', '17093091',
                PREP / 'owner_integration_preparation_17073275/private/results/activation.json', arm)
        except Exception as error:
            result = dict(status='terminal_353_functional_review_rejected', error=repr(error), traceback=traceback.format_exc(),
                          clean_timing_qualified=False, serving_qualified=False)
        for folder in ('results', 'analysis'):
            (output / folder).mkdir(parents=True, exist_ok=False)
        (output / 'results/review.json').write_text(json.dumps(result, indent=2) + '\n')
        (output / 'analysis/report.md').write_text('# Job17093091 terminal ' + arm + ' observations\n\n' +
            result.get('scope', 'Review rejected; see retained traceback.') + '\n\n' + result.get('error', '') +
            '\n\nRegistered reader: h200/20261127_resident_preparation/clean_terminal_preparation_17073275/review_functional.py. '
            'Canonical353/five-private source and closed parent inputs are preserved. Separate clean pilot clock rejection remains binding.\n')
        print(json.dumps(dict(arm=arm, status=result['status'], error=result.get('error'))), flush=True)
        if 'error' in result:
            raise RuntimeError('Terminal review rejected; preserve evidence and investigate before continuing')


if __name__ == '__main__':
    main()
