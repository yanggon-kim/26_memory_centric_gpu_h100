"""Preserve the declared R49 sources after terminal accounting; no GPU work."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PREP = HERE.parent / 'eager_module_launch_preparation_17041196/candidate'
NUM = '0cc870847ff14b2fc332422382c35847f8aa1710529a83d8b75b34fcccede996'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j',
        '17061439', '-o', 'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'], text=True)
    rows = [line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows)==4
    assert len([r for r in rows if r[0] == '17061439']) == 1
    assert {r[0] for r in rows} == {'17061439','17061439.batch','17061439.extern','17061439.0'}
    terminal = {'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY',
                'NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
    assert all((r[0] == '17061439' or r[0].startswith('17061439.')) and
               r[1].split()[0].rstrip('+') in terminal for r in rows)
    declaration = json.loads((PREP / 'results/activation.json').read_text())
    files = declaration['numerical_files']
    assert declaration['numerical_identity'] == NUM
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == NUM
    actual = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts','configs','patches')
              for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert actual == files and len(files) == 345
    private = declaration['orchestration_files']
    assert len(private) == 5 and all(sha(PREP/name) == value for name,value in private.items())
    for folder in ('results','analysis','numerical','private'):
        (HERE/folder).mkdir(exist_ok=False)
    records = []
    for category, source_root, mapping in [('numerical',REPO,files),('private',PREP,private)]:
        for name, expected in sorted(mapping.items()):
            source = source_root/name
            target = HERE/category/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source,target)
            assert sha(source) == sha(target) == expected
            records.append(dict(category=category,original=str(source.relative_to(REPO)),
                                preserved=str(target.relative_to(HERE)),sha256=expected,
                                bytes=target.stat().st_size))
    record = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id='17061439',
        numerical_identity=NUM,numerical_files=len(files),private_files=len(private),records=records,
        accounting=raw,source_declaration=str((PREP/'results/activation.json').relative_to(REPO)),
        source_declaration_sha256=sha(PREP/'results/activation.json'),
        preservation_script_sha256=sha(__file__),GPU_execution=False,
        status='exact_declared_sources_preserved_after_terminal_parent')
    (HERE/'results/preservation.json').write_text(json.dumps(record,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('# R49 source preservation\n\n'
        'After terminal parent and step accounting, preserved all345 declared numerical files '
        'and5 private orchestration files. Every original and copy matches its declared SHA256. '
        'No GPU execution or scientific qualification. Reproduction: `/usr/bin/python3 -B '+
        str((HERE/'preserve.py').relative_to(REPO))+'` (exclusive outputs).\n')
    print({k:record[k] for k in ('status','numerical_files','private_files','GPU_execution')})


if __name__ == '__main__':
    main()
