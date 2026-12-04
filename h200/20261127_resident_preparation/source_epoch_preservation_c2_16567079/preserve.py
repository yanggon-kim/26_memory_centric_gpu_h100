"""Preserve the full R32 numerical epoch before bounded repair promotion."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = next(p for p in ROOT.parents if (p / '.git').is_dir())
NUM = 'c2e241df308e6f9f2c371166a5ee0399c629207e105e723cf92b797e15973813'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    declaration = REPO / 'h200/20261127_resident_preparation/independent_cases_preparation_16530714/results/activation.json'
    data = json.loads(declaration.read_text())
    files = data['numerical_files']
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == NUM
    actual = {str(p.relative_to(REPO)): digest(p)
              for folder in ('scripts', 'configs', 'patches') for p in (REPO / folder).rglob('*')
              if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
    assert actual == files
    for name, expected in files.items():
        source = REPO / name
        target = ROOT / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        shutil.copyfile(source, target)
        assert digest(target) == expected
    for folder in ('results', 'analysis'):
        (ROOT / folder).mkdir(exist_ok=True)
    shutil.copyfile(declaration, ROOT / 'results/source_declaration.json')
    (ROOT / 'results/preservation.json').write_text(json.dumps({
        'status': 'complete_source_epoch_preserved', 'numerical_source_identity': NUM,
        'files': files, 'file_count': len(files), 'original_declaration': str(declaration),
        'original_declaration_sha256': digest(declaration), 'GPU_execution': False,
        'scope': 'Exact historical numerical source only; no measurement qualification.'}, indent=2) + '\n')
    (ROOT / 'analysis/report.md').write_text(
        '# R32 complete numerical source preservation\n\nAll ' + str(len(files))
        + ' numerical script/config/patch files were verified against the R32 declaration '
        'and copied byte for byte before bounded adapter repairs. This preserves '
        'the rejected contention/finite-policy epoch without altering sealed historical evidence '
        'or transferring any timing qualification.\n')
    print('preserved', NUM, len(files), flush=True)


if __name__ == '__main__':
    main()
