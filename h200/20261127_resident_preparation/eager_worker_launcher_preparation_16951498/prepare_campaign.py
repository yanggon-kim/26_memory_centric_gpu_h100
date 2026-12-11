"""Build an inactive opt-in per-arm eager functional campaign entrypoint."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
declaration=json.loads((HERE.parent/'compiler_cache32K_preparation_16915213/candidate/results/activation.json').read_text())
source=REPO/'scripts/native_finite_campaign.py'
assert sha(source)==declaration['numerical_files']['scripts/native_finite_campaign.py']
value=source.read_text()
replacements=[
    ('\ndef main(args):','\n'+(HERE/'campaign_extensions.py').read_text()+'\n\ndef main(args):'),
    ('    from native_finite_actor import pair_frozen_guard\n','    plan=eager_arm(args)\n    from native_finite_actor import pair_frozen_guard\n'),
    ("    assert cutoff-time.time()>1830, 'complete finite functional pilot does not fit'", "    required=(1530 if args.reuse_eager_reference_root else 2640) if plan else 1830\n    assert cutoff-time.time()>required, 'complete finite functional pilot and publication do not fit'"),
    ("    report=root/'analysis/report.md'", "    if plan is not None:\n        outcome.update(eager_control=plan,scope=plan['scope'])\n    report=root/'analysis/report.md'"),
    ("        references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff)", "        if plan is None:\n            references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff)\n        else:\n            from native_finite_references import eager_control_configs\n            workloads=eager_workload_paths(__file__)\n            configs=eager_control_configs(template,args.contexts,args.generated_tokens,workloads)\n            if args.reuse_eager_reference_root:\n                references=reuse_eager_references(args.reuse_eager_reference_root,sessions,configs)\n                outcome['reused_reference_root']=str(args.reuse_eager_reference_root.resolve())\n                outcome['reused_reference_disposition_sha256']=sha(args.reuse_eager_reference_root/'reference_disposition.json')\n            else:\n                references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff,\n                    eager_worker_control=True,workload_files=workloads)"),
    ("        paired=root/'pair';paired.mkdir()", "        if plan is not None:pair=apply_eager_arm(pair,plan)\n        paired=root/'pair';paired.mkdir()"),
    ('        supervision=run(paired,pair,660,cutoff)', '        supervision=run(paired,pair,660,cutoff,profile_eager=True) if plan else run(paired,pair,660,cutoff)'),
    ("            supervision_sha256=sha(paired/'results/finite_pair_supervision.json'))", "            supervision_sha256=sha(paired/'results/finite_pair_supervision.json'))\n        if plan is not None:\n            outcome['publication_receipts']=str(root.parent/(root.name+'_publication_receipts'))\n            report.write_text(report.read_text()+'\\nCompleted intrusive functional arm '+plan['arm']+'. Actual decoder/helper kernel grants require independent review; clean timing, loaded goodput and energy remain unqualified.\\n')\n            write(root/'results/outcome.json',outcome)\n            publish_eager_boundary(root,repository,cutoff)"),
    ("    parser.add_argument('--generated-tokens',type=int,default=64)", "    parser.add_argument('--generated-tokens',type=int,default=64)\n    parser.add_argument('--eager-control-arm',choices=('stock','green132','green112'))\n    parser.add_argument('--reuse-eager-reference-root',type=Path)"),
]
for old,new in replacements:
    assert value.count(old)==1,old
    value=value.replace(old,new,1)
ast.parse(value)
target=HERE/'candidate/native_finite_campaign.py';target.write_text(value)
(HERE/'results/campaign_preparation.json').write_text(json.dumps(dict(status='CPU_candidate_pending_tests_no_activation',
    source='scripts/native_finite_campaign.py',base_sha256=sha(source),candidate=str(target.relative_to(REPO)),
    candidate_sha256=sha(target),builder_sha256=sha(Path(__file__)),extension_sha256=sha(HERE/'campaign_extensions.py'),
    GPU_execution=False,activation_allowed=False,
    note='Per-arm entrypoint only. Owning Slurm/case coordinator and independent kernel reader still required.'),indent=2)+'\n')
print(json.dumps(dict(status='eager_campaign_candidate_built_no_activation',candidate_sha256=sha(target))))
