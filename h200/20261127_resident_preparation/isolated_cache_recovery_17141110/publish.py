"""Publish tested recovery source before submission; preserve all sealed run inputs."""
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())

def main():
    activation=json.loads((HERE/'results/activation_attempt.json').read_text())
    assert activation['status']=='activated_exact_source_verified_no_GPU_not_submitted'
    assert activation['strict_archives_verified']==28 and activation['CPU_checks']==20
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    path=PREP/'results/campaign_progress.json'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=json.loads(path.read_text())
        assert data['current_job_id']=='17141110' and '17141110' in data['closed_job_ids']
        data['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        data['selection_rules']=[('request at most2H200s sequentially; one device for eligible independent recovery, two for paired work; no overlapping replacement allocation' if x=='request only2H200s; no overlapping replacement allocation' else x) for x in data['selection_rules']]
        data['R54_recovery_preparation']=dict(root=str(HERE.relative_to(REPO)),status=activation['status'],
            requested_GPUs=1,CPU_tests=20,strict_archives_verified=28,numerical_source_changed=False,
            GPU_execution=False,GPU_repair_qualified=False,accepted_budget1024_reused=True,
            campaign_scope_unchanged=True,paired_work_requested_GPUs=2)
        data['next_required_action']='Publish and verify recovery source, submit single-H200 C1024whole/chunk4096 once; private FlashInfer namespace and bounded CPU sampling-extension compilation before models. Reuse accepted1024; three fresh4096pairs required. Continue full P0-P5 scope and two-GPU producer/consumer work afterward.'
        data['next_exact_command']='python3 -B '+str((HERE/'submit.py').relative_to(REPO))
        data['next_command']=data['next_exact_command']
        path.write_text(json.dumps(data,indent=2)+'\n')
        subprocess.run(['git','add','--',str(path.relative_to(REPO))],check=True)
    receipt=PREP/'isolated_cache_source_publication_17141110'
    (receipt/'results').mkdir(parents=True,exist_ok=False)
    (receipt/'logs').mkdir()
    spec=importlib.util.spec_from_file_location('cache_recovery_publisher',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py'),'--root',str(HERE),
        '--message','H200: tested single-device isolated-cache recovery for remaining1K4096 physical control','--push']
    result=helper.run_tree(command,receipt/'results/source.json',timeout_s=600,grace_s=5)
    assert result['status']=='completed' and result['returncode']==0 and result['cleanup_complete'] and not result['remaining_pids']
    print(json.dumps({k:result[k] for k in ['status','returncode','cleanup_complete','remaining_pids']}))

if __name__=='__main__':main()
