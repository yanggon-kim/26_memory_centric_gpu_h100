"""Seal finalized R36 roots sequentially, with tracked bounded archive writers."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent/'dose50_prefill32k_preparation_16673999/candidate'
sys.path.insert(0,str(PREP))
from publication import run_tree

def main():
    recovery=json.loads((HERE/'results/terminal_recovery.json').read_text())
    assert recovery['all_parent_and_steps_terminal'] and not recovery['local_archive_checkpoint_writers']
    preservation=HERE.parent/'source_epoch_preservation_14424_16698221/results/preservation.json'
    assert json.loads(preservation.read_text())['status']=='exact_declared_sources_preserved_after_terminal_parent'
    spec=importlib.util.spec_from_file_location('strict_archive_reader',HERE.parent/'allocation_closeout_16473859/review.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    records=[]
    for suffix,bound in [('',1024**3),('_competition',1024**3),('_prefill_traffic',3*1024**3)]:
        root=REPO/('h200/20261206_job16698221_paired_pipeline'+suffix)
        receipt=HERE/'results/archive_processes'/(root.name+'.json')
        run_tree(['/usr/bin/python3','-B',str(REPO/'scripts/archive_h200_priority.py'),
                  '--root',str(root),'--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
                  '--max-source-bytes',str(bound)],receipt,timeout_s=900)
        records.append(module.verify_archive(root))
    with (HERE/'results/verified_run_archives.json').open('x') as f:
        json.dump(records,f,indent=2);f.write('\n')
    print(json.dumps({'run_archives_verified':len(records)}))

if __name__=='__main__':main()
