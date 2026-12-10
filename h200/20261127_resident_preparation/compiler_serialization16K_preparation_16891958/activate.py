"""Activate only the bounded Path-serialization repair after sealed R44 closeout."""
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
BASE = 'eba571c5f24509eb989148c5be79250556a2d5100a33560155a6880a6e8abf6e'
TARGET = '707cc6c7d6c8269ff656121063e408646cdf1884d93dbd2958a60df569ce9a4e'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    assert not sys.argv[1:]
    attempt = HERE/'results/activation_attempt.json'
    assert not attempt.exists(), 'Preserve prior activation attempt; inspect before retry'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert subprocess.check_output(['git','--no-optional-locks','branch','--show-current'],text=True).strip()=='codex/h200-phase01'
        raw = subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16891958',
            '-o','JobIDRaw,State,ExitCode'],text=True)
        rows = [r.split('|') for r in raw.splitlines() if r.strip()]
        assert len(rows)==4 and {r[0] for r in rows}=={'16891958','16891958.batch','16891958.extern','16891958.0'}
        assert all(r[1:3]==['COMPLETED','0:0'] for r in rows)
        queue = subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True)
        assert not queue.strip(), 'Preserve every active or queued job'
        closed = load(PREP/'allocation_closeout_16891958/results/closeout.json')
        final = load(PREP/'results/R44_final_handoff.json')
        pull = load(PREP/'results/R44_safe_ff_pull.json')
        assert closed['status']=='reviewed_closed' and closed['all_eight_archives_verified'] and closed['source_epoch_sealed']
        assert final['status']=='R44_reviewed_closed_archived_remote_verified' and final['strict_archive_count']==9
        assert pull['status']=='completed' and pull['returncode']==0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845','f2bc4f90',final['remote_commit']):
            subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',ancestor,'HEAD'],check=True)
        spec = importlib.util.spec_from_file_location('R45_activation_strict_archive',PREP/'allocation_closeout_16473859/review.py')
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        proofs = closed['archives']+closed['completed_unit_archives']+[final['closeout_archive']]
        assert len({p['root'] for p in proofs})==9
        for proof in proofs:
            actual = reader.verify_archive(REPO/proof['root'])
            assert actual['archive_sha256']==proof['archive_sha256'] and actual['manifest_sha256']==proof['manifest_sha256']
        previous = load(PREP/'compiler_prefill4096_preparation_16868159/candidate/results/activation.json')
        files = {str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
            for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert len(files)==339 and files==previous['numerical_files']
        assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==BASE
        preserved = PREP/'source_epoch_preservation_eba5_16891958'
        for row in load(preserved/'results/preservation.json')['records']:
            assert sha(preserved/row['preserved'])==row['sha256']
        candidate = HERE/'candidate'
        declaration = load(candidate/'results/preparation_declaration.json')
        checks = load(candidate/'results/CPU_preparation_checks.json')
        assert checks['status']=='passed' and checks['tests']==16 and checks['activated'] is False
        assert checks['numerical_identity']==declaration['numerical_identity']==TARGET
        private = {p.name:sha(p) for p in candidate.iterdir() if p.is_file() and p.suffix in ('.py','.sh')}
        assert len(private)==21 and private==declaration['orchestration_files']==checks['orchestration_files']
        changed = [p for p in files if files[p]!=declaration['numerical_files'][p]]
        assert set(changed)=={'scripts/h200_compiler_artifacts.py','scripts/h200_compiler_provenance_pilot.py'}
        record = dict(status='activation_started_no_GPU',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            original_identity=BASE, proposed_identity=TARGET, changed_files=changed,
            prior_accounting=raw, user_queue=queue, strict_archives_verified=9,
            GPU_execution=False, submitted=False)
        with attempt.open('x') as stream:
            json.dump(record,stream,indent=2)
            stream.write('\n')
        try:
            for name in changed:
                source = candidate/Path(name).name
                target = REPO/name
                assert sha(target)==files[name] and sha(source)==declaration['numerical_files'][name]
                assert not target.is_symlink()
                shutil.copyfile(source,target)
                assert sha(target)==declaration['numerical_files'][name]
            result = subprocess.run([sys.executable,'-B',candidate/'checks.py','--activate-after-closeout'],cwd=REPO)
            assert result.returncode==0
            activation = load(candidate/'results/activation.json')
            assert activation['activated'] is True and activation['numerical_identity']==TARGET
            record.update(status='activated_CPU_verified_GPU_pending',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                numerical_files=len(activation['numerical_files']),private_files=len(activation['orchestration_files']),
                CPU_checks_sha256=sha(candidate/'results/CPU_checks.json'))
        except BaseException as error:
            record.update(status='failed_preserve_partial_activation_no_submission',error=repr(error))
            save(attempt,record)
            raise
        save(attempt,record)
        print(json.dumps(record))


if __name__ == '__main__':
    main()
