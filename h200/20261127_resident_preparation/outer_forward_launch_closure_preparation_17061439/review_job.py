"""Terminal-only prospective protocol-v2 arm review with both directions of exported launch closure."""
import argparse,datetime as dt,hashlib,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def joint_observations(profile,closure,role,arm):
 semantic=profile['semantic_launch_review']
 no_structural_gaps=not any(profile[k] for k in ('unresolved_API_kernel_records','outside_capture_launch_rowids','foreign_kernel_globalPids'))
 context=(profile['worker_steps']['status']=='structural_worker_step_context_agreement' if role=='consumer' and arm!='stock'
          else profile['all_observed_capture_kernels_full_context'])
 return bool(closure['passed'] and no_structural_gaps and context
     and semantic['all_core_callbacks_have_launch_correlated_kernels']
     and not semantic['profiler_diagnostics']['blocking_diagnostics'])

def main(args):
 assert args.job.isdigit()
 hashes={str(p):sha(p) for p in (Path(__file__),HERE/'launch_closure.py')}
 reviewer=module('r49_terminal_review',PREP/'outer_forward_review_preparation_17061439/review_arm.py')
 # This method checks all four terminal Slurm rows BEFORE reading active roots,
 # then strict archive/source/reference/payload/process/monitor and module gates.
 result=reviewer.review(args.parent,args.owner,args.job,args.declaration,args.arm,args.closure_record)
 closure=module('r49_bidirectional_launch_closure',HERE/'launch_closure.py')
 observations={}
 for role,profile in result['profiles'].items():
  evidence=closure.read(profile['export']['database'],profile['actor_pid'],'eager_worker_client_and_drain:'+role)
  observations[role]=dict(exported_record_closure=evidence,
    joint_module_launch_and_context_checks_observed=joint_observations(profile,evidence,role,args.arm))
 assert all(sha(path)==digest for path,digest in result['input_sha256'].items())
 assert all(sha(path)==digest for path,digest in hashes.items())
 result.update(bidirectional_observations=observations,closure_reviewer_sha256=hashes,
  status='terminal_functional_module_and_bidirectional_launch_observations_reviewed',
  actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,
  scope='Joint instrumented observations only. Comparison admission must independently assess model/scheduler coverage, launch/context placement, profiler diagnostics and limitations. No optimized-path restriction, clean decoder/producer time, serving goodput/capacity/SLO, transfer drain, physical bytes or energy qualification.')
 root=args.output_root.resolve();assert root.is_relative_to(PREP.resolve())
 for folder in ('results','analysis'):(root/folder).mkdir(parents=True,exist_ok=False)
 (root/'results/review.json').write_text(json.dumps(result,indent=2)+'\n')
 (root/'analysis/report.md').write_text('# Terminal prospective protocol-v2 '+args.arm+' module and launch review\n\n'
  +json.dumps({role:row['joint_module_launch_and_context_checks_observed'] for role,row in observations.items()})
  +'\n\nSee results/review.json for exact strict archive/source/reference/functional/closed-monitor/module/NVTX/context/API checks and unresolved evidence. Instrumented observations do not qualify clean timing, serving or energy.\n')
 print(json.dumps(dict(status=result['status'],job=args.job,arm=args.arm,observations={r:v['joint_module_launch_and_context_checks_observed'] for r,v in observations.items()})))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('parent','owner','declaration','output-root'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--job',required=True);p.add_argument('--arm',choices=('stock','green132','green112'),required=True)
 p.add_argument('--closure-record',type=Path)
 main(p.parse_args())
