"""Publish archive receipts from a separate open unit, preserving sealed inputs."""
import shutil
import subprocess
import sys
import traceback
from pathlib import Path


def archive_and_handoff(root, python=None, *, max_source_bytes=256*1024**2, timeout_s=180):
    if type(max_source_bytes) is not int or max_source_bytes <= 0:
        raise ValueError("max_source_bytes must be a positive integer")
    if type(timeout_s) is not int or timeout_s <= 0:
        raise ValueError("timeout_s must be a positive integer")
    from h200_priority_campaign import PACKAGE, load, write, sha, publish, limitation
    root = Path(root)
    target = root.with_name(root.name+'_archive_handoff')
    target.mkdir(exist_ok=False)
    for name in ('results', 'analysis'):
        (target/name).mkdir()
    (target/'analysis/report.md').write_text('# Archive handoff\n\nSource evidence: '+str(root)+'. No new measurements.\n')
    write(target/'results/archive_budget.json', dict(max_source_bytes=max_source_bytes, timeout_s=timeout_s, checksum_policy='unchanged full member and destination verification'))
    try:
        subprocess.run([python or sys.executable, PACKAGE/'scripts/archive_h200_priority.py',
                        '--root', root, '--destination',
                        '/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
                        '--max-source-bytes', str(max_source_bytes)],
                       check=True, timeout=timeout_s)
    except Exception as error:
        write(target/'results/failure.json',dict(error=repr(error),traceback=traceback.format_exc(),source_root=str(root)))
        limitation(target,'archive_transfer',repr(error),'results/failure.json',
                   'Bounded member and transfer checksum verification; originals retained',
                   'Inspect archive process and receipt state, then resume verification without modifying sealed evidence')
        publish(target,'H200: preserve archive failure in separate handoff unit')
        raise
    # Successful archive verification seals root. All later writes go elsewhere.
    receipts = list((root/'results').glob('archive_transfer_*.json'))
    assert len(receipts) == 1, 'one fresh archive receipt required'
    receipt = receipts[0]
    assert load(receipt)['status'] == 'archive_transfer_verified'
    references = []
    for source in sorted((root/'results').glob('archive_*.json')):
        shutil.copyfile(source, target/'results'/source.name)
        references.append(dict(path=str(source), sha256=sha(source)))
    write(target/'results/sealed_source.json', dict(root=str(root), records=references,
          scope='Receipt publication only. Sealed evidence inputs are not rewritten.'))
    with (target/'analysis/report.md').open('a') as stream:
        stream.write('\nVerified receipt: '+str(receipt)+'.\n')
    # Include original receipts in Git without invoking a writer on sealed root.
    import fcntl
    with (PACKAGE/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(['git','add','--',*[str(Path(r['path']).relative_to(PACKAGE))
                       for r in references]], cwd=PACKAGE, check=True)
    publish(target, 'H200: publish verified archive receipts without rewriting sealed evidence')
    return target
