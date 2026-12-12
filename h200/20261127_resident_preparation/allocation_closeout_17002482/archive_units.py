"""R47 terminal sealing. Never edit an input after its archive starts."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
contracts=module('r47_contracts',PREP/'eager_terminal_review_preparation_16951498/contracts.py')
reader=module('r47_archives',PREP/'allocation_closeout_16473859/review.py')
sealer=module('r47_seals',PREP/'pipeline_review_16726763/read_phase_provenance.py')
publication=module('r47_publication',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
closed=module('r47_closed_publishers',PREP/'eager_owner_recovery_preparation_16951498/recover_owner.py')
parent=REPO/'h200/20261212_job17002482_native_functional_c4096_eagerref_finite_eager_workers'
owner=REPO/'h200/20261212_job17002482_eager_owner'

def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17002482','-o','JobIDRaw,State,ExitCode'],text=True)
    contracts.terminal(raw,'17002482')
    try:os.kill(414895,0)
    except ProcessLookupError:pass
    else:raise AssertionError('watcher still live')
    receipt=json.loads((HERE/'results/publications/diagnosis_and_repair.json').read_text())
    assert receipt['status']=='completed' and receipt['cleanup_complete'] and receipt['returncode']==0
    records,hashes,receipts=closed.collect_closed(owner,json.loads((owner/'results/publication_journal.json').read_text()))
    assert len(records)==5 and all(r['status']=='remote_verified_after_closed_publisher' for r in receipts)
    initial,_=sealer.seal(parent,reader)
    roots=[owner,owner.with_name(owner.name+'_publication_evidence')]
    roots += [Path(record['root']) for record in records]
    # Published handoff holds copied parent receipts, not an independent seal.
    roots += [REPO/'h200/20261212_job17002482_locality_stage',
        PREP/'source_epoch_preservation_be6e_17002482',PREP/'queue_watch_17002482']
    proofs=[initial]
    for root in roots:
        if not list((root/'results').glob('archive_transfer_*.json')):
            publication.run_tree([sys.executable,'-B',str(REPO/'scripts/archive_h200_priority.py'),
                '--root',str(root),'--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
                '--max-source-bytes',str(256*1024**2)],
                HERE/'results/archive_processes'/(root.name+'.json'),timeout_s=600)
        proof,_=sealer.seal(root,reader)
        proofs.append(proof)
        print(json.dumps({'root':proof['root'],'sha256':proof['archive_sha256']}),flush=True)
    assert all(contracts.sha(path)==digest for path,digest in hashes.items())
    with (HERE/'results/terminal_unit_archives.json').open('x') as f:
        json.dump(proofs,f,indent=2);f.write('\n')

if __name__=='__main__':main()
