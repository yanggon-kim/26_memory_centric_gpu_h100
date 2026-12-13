"""Terminal-only immutable evidence-unit archives; do not checkpoint sealed roots."""
from pathlib import Path
import datetime as dt,hashlib,importlib.util,json,subprocess
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 contracts=module('terminal_archive_contracts',PREP/'eager_semantic_review_preparation_17041196/contracts.py')
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True);rows=contracts.terminal(raw,'17061439')
 assert not Path('/proc/574729').exists(),'queue watcher still live'
 archive=module('terminal_archive_creator',REPO/'scripts/archive_h200_priority.py')
 reviewer=module('terminal_archive_verifier',PREP/'allocation_closeout_16473859/review.py')
 sealer=module('terminal_archive_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py')
 destination=Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives')
 roots=[p for p in sorted((REPO/'h200').glob('20261212_job17061439*')) if p.is_dir() and not p.name.endswith('_archive_handoff')]
 roots += [PREP/n for n in ['source_epoch_preservation_0cc8_17061439','queue_watch_17061439','allocation_start_17061439','allocation_observer_17061439','finite_outer_hook_diagnosis_17061439','outer_forward_repair_preparation_17061439','prefill_import_repair_preparation_17061439','prefill_report_recovery_17061439','outer_forward_publication_17061439','terminal_publication_17061439']]
 proofs=[]
 for root in roots:
  if not list((root/'results').glob('archive_transfer_*.json')):archive.archive(root,destination,max_bytes=2*1024**3)
  proof,_=sealer.seal(root.resolve(),reviewer);proofs.append(proof)
  (HERE/'results/archives.json').write_text(json.dumps(dict(status='sealing',terminal_accounting=rows,proofs=proofs),indent=2)+'\n')
  print('STRICT_SEALED',root.name,flush=True)
 result=dict(status='all_closed_R49_units_strictly_sealed',terminal_accounting=rows,proofs=proofs,roots=[str(r) for r in roots],count=len(roots),source_unchanged=True,scientific_qualified=False)
 (HERE/'results/archives.json').write_text(json.dumps(result,indent=2)+'\n')
 print('COMPLETE',len(roots),flush=True)
if __name__=='__main__':main()
