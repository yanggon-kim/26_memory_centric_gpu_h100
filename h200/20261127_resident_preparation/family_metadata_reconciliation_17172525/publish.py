"""Publish existing-evidence reconciliation; exclude all live and sealed run roots."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
proof=json.loads((HERE/'results/reconciliation.json').read_text())
assert proof['status']=='family_metadata_reconciled_from_existing_evidence' and not proof['GPU_execution']
receipt=PREP/'family_metadata_publication_17172525'
(receipt/'results').mkdir(parents=True,exist_ok=False)
(receipt/'logs').mkdir()
spec=importlib.util.spec_from_file_location('family_metadata_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
result=helper.run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
    '--message','H200: reconcile family labels with11 accepted physical contrasts and terminal worker rejection','--push'],
    receipt/'results/reconciliation.json',timeout_s=600,grace_s=5)
assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))
