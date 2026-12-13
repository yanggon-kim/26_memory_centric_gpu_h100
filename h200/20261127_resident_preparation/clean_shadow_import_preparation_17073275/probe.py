"""CPU-only joint import probe; no actor/controller main functions are called."""
import hashlib
import importlib
import importlib.abc
import json
from pathlib import Path
import sys

shadow=Path(sys.argv[1]).resolve()
private=shadow/'h200/staged_owner/private'
blocked=('torch','pynvml','cupy','vllm','transformers','numba')
assert not any(name.split('.')[0] in blocked for name in sys.modules)


class NoGPUImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in blocked:
            raise RuntimeError('GPU/model library import forbidden in CPU import probe: '+fullname)


def audit(event,args):
    if event in ('subprocess.Popen','os.system','os.fork','os.forkpty','os.exec','os.posix_spawn','socket.connect','socket.bind'):
        raise RuntimeError('Process/network side effect forbidden during module import: '+event)


sys.meta_path.insert(0,NoGPUImports());sys.addaudithook(audit)
sys.path[:0]=[str(shadow/'scripts'),str(private)]
names=('h200_eager_worker_host_role','worker_host_clock','closed_finite_proof',
    'h200_actor_completion','h200_session','h200_eager_worker_host_campaign',
    'h200_review_eager_worker_host','h200_eager_worker_host_quant',
    'h200_review_eager_worker_quant','h200_closed_worker_admission',
    'h200_native_functional_campaign','h200_process_group',
    'allocation_entrypoint','clean_followup','publication','thermal_guard')
modules={name:importlib.import_module(name) for name in names}
rows=[]
for name,value in modules.items():
    path=Path(value.__file__).resolve()
    assert path.is_relative_to(shadow), 'import escaped isolated source: '+str(path)
    rows.append(dict(name=name,path=str(path.relative_to(shadow)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
pilot=modules['h200_eager_worker_host_campaign'];quant=modules['h200_eager_worker_host_quant']
questions={}
for question in ('decoder_full_vs_restricted','producer_connector_penalty'):
    p=pilot.phases(question);q=quant.phases(question)
    assert set(p)=={(arm,condition) for label,arm,condition in q}
    cases=quant.fixed_cases(question)
    assert len(cases)==9 and {c['acquisition'] for c in cases}=={0,1,2}
    questions[question]=dict(pilot_phases=p,quantitative_phases=q,fresh_quantitative_cases=len(cases))
assert modules['clean_followup'].ENTRY in modules['thermal_guard'].ENTRIES
for name in quant.ACTOR_FILES:assert (shadow/'scripts'/name).is_file()
assert modules['allocation_entrypoint'].REPO==shadow
assert modules['h200_native_functional_campaign'].PACKAGE==shadow
assert modules['h200_session'].PACKAGE==shadow
assert not any(name.split('.')[0] in blocked for name in sys.modules)
print(json.dumps(dict(status='isolated_joint_import_and_phase_checks_passed',modules=rows,questions=questions,
    blocked_GPU_model_packages=list(blocked),GPU_model_packages_imported=[],GPU_execution=False,
    controller_or_actor_main_called=False,process_and_network_side_effects_forbidden=True)))
