"""Build inactive parent/dispatch adapters from the unchanged queued source."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
declaration=json.loads((HERE.parent/'compiler_cache32K_preparation_16915213/candidate/results/activation.json').read_text())
(HERE/'candidate').mkdir(exist_ok=True);(HERE/'results').mkdir(exist_ok=True)


def build(name,replacements):
    source=REPO/'scripts'/name;assert sha(source)==declaration['numerical_files']['scripts/'+name]
    value=source.read_text()
    for old,new in replacements:
        assert value.count(old)==1,old
        value=value.replace(old,new,1)
    ast.parse(value)
    target=HERE/'candidate'/name;target.write_text(value)
    return dict(source='scripts/'+name,base_sha256=sha(source),candidate=str(target.relative_to(REPO)),candidate_sha256=sha(target))


dispatch=build('h200_finite_dispatch.py',[
    ('\ndef scope(args):','\n'+(HERE/'dispatch_extensions.py').read_text()+'\n\ndef scope(args):'),
    ("    finite = getattr(args, 'finite_distinct_first', False)","    if eager_scope(args):return True\n    finite = getattr(args, 'finite_distinct_first', False)"),
    ('    return 2640 if scope(args) else 2400','    if eager_scope(args):return 3780\n    return 2640 if scope(args) else 2400'),
])
parent=build('h200_native_functional_campaign.py',[
    ('cutoff = (end-dt.timedelta(seconds=900)).timestamp()',"cutoff = (end-dt.timedelta(seconds=1200 if getattr(args,'finite_eager_workers',False) else 900)).timestamp()"),
    ('assert context in (128,16384,32704) and context+64<=32768','assert context in (128,4096,16384,32704) and context+64<=32768'),
    ("    reference_engine=getattr(args,'reference_engine','graph')", "    if context==4096:assert getattr(args,'finite_eager_workers',False)\n    reference_engine=getattr(args,'reference_engine','graph')"),
    ("'scope':'Actual EndTime minus15minute closeout. First-hour preemption eligibility is a risk, not an allocation deadline; preserve each completed case and partial acquisitions. No guaranteed lease.'", "'scope':('Actual EndTime minus20minute closeout.' if getattr(args,'finite_eager_workers',False) else 'Actual EndTime minus15minute closeout.')+' First-hour preemption eligibility is a risk, not an allocation deadline; preserve each completed case and partial acquisitions. No guaranteed lease.'"),
    ("    if finite: suffix += '_finite_distinct'","    if finite:suffix += '_finite_eager_workers' if getattr(args,'finite_eager_workers',False) else '_finite_distinct'"),
    ("'basis':('Component540s, concurrent distinct-reference/controller1860s, preparation/publication240s.' if finite else","'basis':('Component540s plus first eager worker arm2700s and preparation/publication540s; later arms need1590s each;20minute closeout reserve.' if getattr(args,'finite_eager_workers',False) else\n            'Component540s, concurrent distinct-reference/controller1860s, preparation/publication240s.' if finite else"),
    ("'closeout_buffer_s':900,'idle_required_s':10", "'closeout_buffer_s':1200 if getattr(args,'finite_eager_workers',False) else 900,'idle_required_s':10"),
    ("            outcome.update(run_finite(root,bases,component,cutoff))", "            if getattr(args,'finite_eager_workers',False):\n                from h200_finite_dispatch import run_eager\n                outcome.update(run_eager(root,bases,component,cutoff))\n            else:outcome.update(run_finite(root,bases,component,cutoff))"),
    ("        archive_and_handoff(root,PYTHON)","        if getattr(args,'finite_eager_workers',False):\n            archive_and_handoff(root,PYTHON,max_source_bytes=3*1024**3,timeout_s=900)\n        else:archive_and_handoff(root,PYTHON)"),
    ("choices=(128,16384,32704),default=128", "choices=(128,4096,16384,32704),default=128"),
    ("    args=parser.parse_args()", "    parser.add_argument('--finite-eager-workers',action='store_true',help='Owned all-eager C4096 stock/Green132/Green112 functional controls; no clean timing or serving admission')\n    args=parser.parse_args()"),
    ("    if not args.finite_distinct_first:","    if not args.finite_distinct_first and not args.finite_eager_workers:"),
])
path=HERE/'results/preparation.json';path.write_text(json.dumps(dict(status='CPU_owner_dispatch_candidates_pending_tests_not_activated',
    candidates=[dispatch,parent],builder_sha256=sha(Path(__file__)),extension_sha256=sha(HERE/'dispatch_extensions.py'),
    GPU_execution=False,activation_allowed=False,
    remaining='Private submission/staging source declaration and bounded parent publication/archive closeout still need integration; no Slurm job submitted.'),indent=2)+'\n')
print(json.dumps(dict(status='owner_dispatch_candidates_built_no_activation',candidates=2)))
