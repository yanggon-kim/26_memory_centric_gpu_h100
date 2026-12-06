"""Seal completed R35 evidence units; later metadata belongs to closeout only."""
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
PREP = HERE.parent
sys.path.insert(0,str(PREP/'publication_recovery_16636550/candidate'))
from publication import run_tree

names = ['source_epoch_preservation_14424_16673999','pipeline_review_16673999',
         'nvidia_curve_handoff_16673999','queue_watch_16673999',
         'producer_phase_protocol_audit_16673999','producer_compute_phase_preparation_16673999']
spec = importlib.util.spec_from_file_location('strict_archive_reader',PREP/'allocation_closeout_16473859/review.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
proofs = []
for name in names:
    root = PREP/name
    assert not list((root/'results').glob('archive_transfer_*.json')), 'already sealed; inspect before retry'
    run_tree([sys.executable,REPO/'scripts/archive_h200_priority.py','--root',root,
              '--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
              '--max-source-bytes',str(256*1024**2)],
             HERE/'results/archive_processes'/(name+'.json'),timeout_s=600)
    proof = reader.verify_archive(root)
    proofs.append(proof)
    print(json.dumps(proof),flush=True)
with (HERE/'results/completed_unit_archives.json').open('x') as stream:
    json.dump(proofs,stream,indent=2);stream.write('\n')
