"""Copy a verified preserved numerical epoch as data into a fresh workspace.

Does not create an allocated-device session or admit any GPU execution. The
future allocation adapter must bind actual ownership, runtime/model, UUID,
deadline, supervised smoke and idle gates before using the official freezer.
"""
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def materialize(epoch_root,destination):
    epoch_root=Path(epoch_root).resolve();destination=Path(destination).resolve()
    assert not destination.exists() and not destination.is_relative_to(epoch_root)
    receipts=list((epoch_root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    receipt=json.loads(receipts[0].read_text())
    assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified']
    assert sha(receipt['archive'])==receipt['archive_sha256']
    assert sha(receipt['source_manifest'])==receipt['manifest_sha256']
    manifest=json.loads(Path(receipt['source_manifest']).read_text())
    files={row['path']:row['sha256'] for row in manifest['files']}
    record_path=epoch_root/'results/preservation.json'
    assert sha(record_path)==files['results/preservation.json']
    record=json.loads(record_path.read_text())
    expected=record['files'];identity=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
    assert identity==record['identity'] and len(expected)==record['file_count']
    source=epoch_root/'source_tree'
    for name,digest in expected.items():
        assert files['source_tree/'+name]==digest and sha(source/name)==digest
    destination.mkdir(parents=True,exist_ok=False)
    for name,digest in expected.items():
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,target);assert sha(target)==digest
    copied={str(p.relative_to(destination)):sha(p) for p in destination.rglob('*') if p.is_file()}
    assert copied==expected
    return dict(identity=identity,files=copied,source_commit=record['source_commit_at_preservation'],
        source_preservation=str(epoch_root),destination=str(destination),
        scope='Verified independent data copy only; no allocated session, GPU or timing qualification.')
