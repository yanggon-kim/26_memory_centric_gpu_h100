"""Seal completed R46 source, scoped reviews and stopped observers once."""
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0, str(PREP/'compiler_prefill4096_preparation_16868159/candidate'))
from publication import run_tree, assert_publishers_stopped

receipt = json.loads((HERE/'results/publications/review_publication.json').read_text())
assert receipt['status'] == 'completed' and receipt['returncode'] == 0
assert receipt['cleanup_complete'] and not receipt['remaining_pids']
spec = importlib.util.spec_from_file_location('strict_R46_archive_reader', PREP/'allocation_closeout_16473859/review.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
names = ('source_epoch_preservation_576b_16951498',
    'compiler_cache32K_review_preparation_16915213', 'compiler_thermal_review_16951498',
    'queue_watch_16951498', 'allocation_observer_16951498')
assert_publishers_stopped([PREP/name for name in names])
proofs = []
for name in names:
    root = (PREP/name).resolve()
    assert not list((root/'results').glob('archive_transfer_*.json')), 'Already sealed; inspect before retry'
    run_tree([sys.executable, REPO/'scripts/archive_h200_priority.py', '--root', root,
        '--destination', '/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
        '--max-source-bytes', str(256*1024**2)],
        HERE/'results/archive_processes'/(name+'.json'), timeout_s=600)
    proof = reader.verify_archive(root)
    proofs.append(proof)
    print(json.dumps(dict(root=name, archive_sha256=proof['archive_sha256'])), flush=True)
with (HERE/'results/completed_unit_archives.json').open('x') as stream:
    json.dump(proofs, stream, indent=2)
    stream.write('\n')
