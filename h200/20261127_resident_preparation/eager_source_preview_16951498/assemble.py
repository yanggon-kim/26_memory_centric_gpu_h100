"""Assemble and check proposed source off to the side; no promotion/submission."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    (HERE/'results').mkdir(exist_ok=False)
    state=dict(status='checking_sources',GPU_execution=False,model_evaluation=False,
        source_promoted=False,submission_attempted=False,activation_file_created=False)
    def save():(HERE/'results/preview.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        queued=PREP/'compiler_cache32K_preparation_16915213/candidate'
        declaration=json.loads((queued/'results/activation.json').read_text())
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
            for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        assert actual==declaration['numerical_files'] and len(actual)==339
        assert len(declaration['orchestration_files'])==21 and all(sha(queued/name)==value for name,value in declaration['orchestration_files'].items())
        source_manifest=PREP/'eager_owner_preparation_16951498/results/prospective_sources.json'
        proposed=json.loads(source_manifest.read_text())
        proposal_path=PREP/'eager_launch_preparation_16951498/results/source_declaration_draft.json'
        proposal=json.loads(proposal_path.read_text())
        assert proposal['status']=='draft_not_activated_not_submitted'
        assert proposal['numerical_files']==proposed['numerical_files'] and len(proposed['numerical_files'])==342
        assert proposal['numerical_identity']==proposed['proposed_identity']
        assert hashlib.sha256(json.dumps(proposed['numerical_files'],sort_keys=True).encode()).hexdigest()==proposed['proposed_identity']
        overrides={row['destination']:row for row in proposed['files']};assert len(overrides)==len(proposed['files'])==11
        future=HERE/'future_repository';future.mkdir(exist_ok=False)
        for name,expected in proposed['numerical_files'].items():
            source=REPO/(overrides[name]['source'] if name in overrides else name)
            assert sha(source)==expected
            target=future/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            assert sha(target)==expected
        private=HERE/'future_orchestration';private.mkdir(exist_ok=False)
        original_private=PREP/'eager_launch_preparation_16951498/candidate'
        for name,expected in proposal['orchestration_files'].items():
            assert sha(original_private/name)==expected
            target=private/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original_private/name,target)
            assert sha(target)==expected
        state.update(status='running_CPU_interface_probe',future_numerical_identity=proposed['proposed_identity'],
            numerical_files=342,private_files=3,candidate_overrides=11,source_manifest_sha256=sha(source_manifest),
            source_proposal_sha256=sha(proposal_path));save()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
            PYTHONPATH=str(future/'scripts'))
        for key in ('H200_SESSION_CONFIG','SLURM_JOB_ID'):env.pop(key,None)
        command=[sys.executable,'-B',str(HERE/'probe.py'),'--repository',str(future),'--private',str(private),
            '--proposal',str(proposal_path),'--fixtures',str(HERE/'CPU_fixtures'),
            '--tokenizer-check',str(PREP/'eager_tokenizer_preflight_16951498/results/preflight.json'),
            '--template',str(REPO/'h200/20261125_priority_preparation/qwen32b_smoke.json')]
        result=subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
        (HERE/'results/interface_probe.log').write_text(result.stdout)
        assert result.returncode==0, 'assembled source interface probe failed'
        state['interface_probe']=json.loads(result.stdout.splitlines()[-1]);state['legacy_CPU_tests']=[];save()
        for pattern in ('test_h200_actor_completion.py','test_h200_finite_dispatch.py','test_h200_native_functional_campaign.py'):
            command=[sys.executable,'-B','-m','unittest','discover','-s',str(future/'scripts'),'-p',pattern,'-v']
            result=subprocess.run(command,cwd=future,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            log=HERE/'results'/(pattern+'.log');log.write_text(result.stdout)
            counts=re.findall(r'Ran (\d+) tests?',result.stdout)
            state['legacy_CPU_tests'].append(dict(pattern=pattern,returncode=result.returncode,
                tests=int(counts[-1]) if counts else None,log_sha256=sha(log)));save()
            assert result.returncode==0 and counts, 'assembled source legacy regression: '+pattern
        assert all(sha(future/name)==value for name,value in proposed['numerical_files'].items())
        assert all(sha(private/name)==value for name,value in proposal['orchestration_files'].items())
        assert all(sha(REPO/name)==value for name,value in actual.items())
        assert all(sha(queued/name)==value for name,value in declaration['orchestration_files'].items())
        assert not (private/'results/activation.json').exists() and not (original_private/'results/activation.json').exists()
        state.update(status='CPU_assembled_source_interfaces_and_legacy_tests_passed_not_activated',
            canonical339andprivate21_unchanged=True,checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            total_legacy_CPU_tests=sum(row['tests'] for row in state['legacy_CPU_tests']),
            source_assembly_sha256=sha(Path(__file__)),interface_probe_sha256=sha(HERE/'probe.py'))
    except BaseException as error:
        state.update(status='CPU_source_preview_failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:save()
    print(json.dumps({key:state[key] for key in ('status','future_numerical_identity','total_legacy_CPU_tests','canonical339andprivate21_unchanged')}))


if __name__=='__main__':main()
