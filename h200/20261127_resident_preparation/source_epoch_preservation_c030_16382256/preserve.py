"""Preserve the exact current numerical epoch as data for future case resumption.

No activation, session change, GPU execution or Slurm submission. New cases
must copy/verify this tree into their own workspace and pass all usual gates.
"""
import hashlib
import json
from pathlib import Path
import datetime as dt
import subprocess

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
HERE=Path(__file__).resolve().parent
EXPECTED='c0300aac17ab1e0da64a5eeb3c5326921706d058791b1c93d1e00a09bebc8230'


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    target=HERE/'source_tree';assert not target.exists(),'immutable preservation already exists'
    paths=[p for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')]
    contents={str(p.relative_to(REPO)):p.read_bytes() for p in paths}
    hashes={name:sha(value) for name,value in contents.items()}
    identity=sha(json.dumps(hashes,sort_keys=True).encode());assert identity==EXPECTED
    original=REPO/'h200/20261130_job16382256_native_functional_c16384_eagerref_finite_distinct/gpu0/environment'/('source_freeze_'+EXPECTED[:12]+'.json')
    manifest=json.loads(original.read_text());assert manifest['identity']==identity and manifest['files']==hashes
    for name,data in contents.items():
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        assert sha(path.read_bytes())==hashes[name]
    # Recheck live inputs after copying: no mixed mutable-source epoch.
    assert all(sha((REPO/name).read_bytes())==digest for name,digest in hashes.items())
    actual={str(p.relative_to(target)):sha(p.read_bytes()) for p in target.rglob('*') if p.is_file()}
    assert actual==hashes and sha(json.dumps(actual,sort_keys=True).encode())==EXPECTED
    result=dict(status='exact_numerical_epoch_preserved_as_data',checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        identity=identity,files=hashes,file_count=len(hashes),bytes=sum(len(v) for v in contents.values()),
        original_live_session_manifest=str(original),original_live_session_manifest_sha256=sha(original.read_bytes()),
        source_tree=str(target),source_commit_at_preservation=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip(),
        canonical_source_modified=False,active_or_queued_session_modified=False,new_GPU_measurements=False,
        future_scope='Copy into a fresh workspace and reverify every byte/identity. Bind only to actually allocated UUID/runtime/model/session and original source/output/clock/isolation gates. This snapshot grants no timing pooling, HF reuse, placement or deployment acceptance.')
    (HERE/'results/preservation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))


if __name__=='__main__':main()
