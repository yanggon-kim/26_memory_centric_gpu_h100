"""Seal completed R39 source, scientific review and terminal watcher exactly once."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_model_clock_preparation_16726763/candidate'))
from publication import run_tree

spec=importlib.util.spec_from_file_location('strict_R39_archive_reader',PREP/'allocation_closeout_16473859/review.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
proofs=[]
for name in ('source_epoch_preservation_7d56_16751742','pipeline_review_16751742','queue_watch_16751742'):
    root=(PREP/name).resolve()
    assert not list((root/'results').glob('archive_transfer_*.json')),'Already sealed; inspect before retry'
    run_tree([sys.executable,REPO/'scripts/archive_h200_priority.py','--root',root,
        '--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
        '--max-source-bytes',str(256*1024**2)],HERE/'results/archive_processes'/(name+'.json'),timeout_s=600)
    proof=reader.verify_archive(root);proofs.append(proof);print(json.dumps(proof),flush=True)
with (HERE/'results/completed_unit_archives.json').open('x') as stream:
    json.dump(proofs,stream,indent=2);stream.write('\n')
