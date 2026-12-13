"""Close remaining terminal review units, publish closeout, then seal it."""
from pathlib import Path
import importlib.util,json,subprocess,sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
EXEC=PREP/'final_handoff_execution_17061439'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def main():
 contracts=module('final_terminal_contracts',PREP/'eager_semantic_review_preparation_17041196/contracts.py')
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True);contracts.terminal(raw,'17061439')
 creator=module('tail_archive_creator',REPO/'scripts/archive_h200_priority.py')
 checker=module('tail_archive_checker',PREP/'allocation_closeout_16473859/review.py')
 sealer=module('tail_archive_sealer',PREP/'pipeline_review_16726763/read_phase_provenance.py')
 publisher=module('tail_bounded_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
 destination=Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives')
 initial=json.loads((PREP/'terminal_archive_preparation_17061439/results/archives.json').read_text());assert initial['count']==23
 proofs=list(initial['proofs'])
 roots=sorted(PREP.glob('eager_terminal_review_17061439_*'))
 roots += [PREP/n for n in ['semantic_reader_path_repair_17061439','terminal_archive_preparation_17061439','eager_semantic_review_preparation_17041196','review_publication_17061439']]
 assert len(roots)==13
 for root in roots:
  creator.archive(root,destination,max_bytes=2*1024**3)
  proof,_=sealer.seal(root.resolve(),checker);proofs.append(proof)
  print('TAIL_STRICT_SEALED',root.name,flush=True)
 assert len(proofs)==36 and len({p['root'] for p in proofs})==36
 closeout=PREP/'allocation_closeout_17061439'
 save(closeout/'results/underlying_archives.json',dict(status='all36underlying_units_strictly_sealed',proofs=proofs,count=len(proofs)))
 record=json.loads((closeout/'results/closeout.json').read_text());record.update(underlying_strict_archive_count=len(proofs),source_epoch_sealed=True,status='reviewed_closed_semantics_rejected_partial_physical')
 save(closeout/'results/closeout.json',record)
 with (closeout/'analysis/report.md').open('a') as f:f.write('\nFinal closeout:36underlying evidence units strictly sealed, including all9terminal review attempts and exact reader repair source. No full semantic or complete1Kphysical comparison admitted. The closeout itself will be sealed only after this final publication closes.\n')
 command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(closeout),'--message','Finalize R49 closeout with36strict underlying archive proofs','--push']
 publisher.run_tree(command,EXEC/'results/closeout_publication.json',timeout_s=600,grace_s=5)
 creator.archive(closeout,destination,max_bytes=2*1024**3)
 proof,_=sealer.seal(closeout.resolve(),checker);proofs.append(proof)
 comparison=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
 assert len(proofs)==37
 record=dict(status='R49_reviewed_closed_archived',job_id='17061439',branch='codex/h200-phase01',comparison_remote_commit=comparison,archive_count=len(proofs),archives=proofs,allocation_GPU_hours=2183*2/3600,closed_GPU_hours_total=72.3722222222222,qualified_coverage_percent_estimate=34,completed=['Three stock/Green132/Green112 paired functional captures pushed, source-bound full64references and raw profiler evidence retained','All6 collectors have zero blocking profiler diagnostics; all384layer binding counts match (observer scope)','Fresh1Ksmoke/full64dynamic+unchangedStaticCache; one whole NCU capture and separate CPU export retained','Exact345numerical+5private source epoch preserved;9outer-forward CPU tests,3CPU import process tests,33reader guards passed'],blocked=['Full semantic gate rejected on missing model_outer callbacks in all3 final terminal readers','Complete1Kwhole/chunk256physical comparison absent: missing hashlib stopped afterfirstof6captures','Clean producer/connector/decoder timing, serving goodput/capacity and primaryenergy remain pending'],repairs_activated=False,active_or_pending_job=None,next_command='git pull --ff-only',next_action='Prepare a NEW protocol-v2 source/reader/owner epoch with tested CPU import repair, pass all publication/admission guards, then submit sequential2H200 job. Preserve all37sealed roots; do not checkpoint them again.',full_goal_complete=False)
 save(HERE/'results/handoff.json',record)
 (HERE/'analysis/report.md').write_text('# R49 handoff\n\nNormal2183s allocation; full semantic qualification remains rejected and1Kphysical comparison incomplete. All37evidence units strictly sealed. Both repairs are CPU-ready and inactive. No GPU job is active. Full campaign remains active (~34%qualified coverage).\n\nNext exact repository command: `git pull --ff-only`, then source-version/validate repaired launch and submit next sequential two-H200 job. See results/handoff.json for all archive proofs, completed/blocked scopes and comparison remote SHA.\n')
 command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),'--message','Publish R49 handoff with37strict seals and exact repair continuation','--push']
 publisher.run_tree(command,EXEC/'results/handoff_publication.json',timeout_s=600,grace_s=5)
 print('FINAL_HANDOFF_PUBLISHED',flush=True)
if __name__=='__main__':main()
