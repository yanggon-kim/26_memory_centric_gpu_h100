"""Stage byte-verified runtime/model assets on the allocated node, without installs."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import tempfile
import time

from h200_locality_assets import extract

REVISION = '5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
MODEL = 'Qwen/Qwen2.5-32B-Instruct'
DEFAULT_PYTHON = '/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python'
EXPECTED = {'torch':'2.11.0+cu130','vllm':'0.22.1','transformers':'4.57.6','numpy':'2.2.6'}
DISTRIBUTIONS = {'torch':'2.11.0','vllm':'0.22.1','transformers':'4.57.6','numpy':'2.2.6'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def make_plan(runtime_receipt,model_receipt,output):
    assert not Path(output).exists(), 'preserve prior plans'
    runtime=json.loads(Path(runtime_receipt).read_text());model=json.loads(Path(model_receipt).read_text())
    for row,kind in ((runtime,'runtime'),(model,'model')):
        assert row['status']=='asset_bundle_built' and row['kind']==kind
        assert Path(row['archive']).stat().st_size==row['archive_bytes']
        assert 0<row['file_bytes']<=80*1024**3
    assert Path(runtime['source']).resolve()==Path(DEFAULT_PYTHON).parent.parent.resolve()
    assert Path(model['source']).name==REVISION
    config=Path(model['source'])/'config.json'
    data=dict(schema_version=2,runtime=runtime,model=model,model_id=MODEL,model_revision=REVISION,
        model_config_sha256=digest(config),maximum_asset_bytes=80*1024**3,
        expected_packages=EXPECTED,expected_distributions=DISTRIBUTIONS,created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        scope='Storage relocation only; fresh GPU/runtime/output qualification required.')
    write(output,data);return data


def make_launchers(runtime,destination):
    """Leave archived files intact; bypass old absolute Python console shebangs."""
    runtime=Path(runtime);destination=Path(destination);destination.mkdir(exist_ok=False)
    python=runtime/'bin/python';rows=[]
    for entry in sorted((runtime/'bin').iterdir()):
        if entry.is_symlink() or not entry.is_file():continue
        with entry.open('rb') as stream:first=stream.readline(4096)
        if not first.startswith(b'#!') or b'python' not in first.lower():continue
        launcher=destination/entry.name
        launcher.write_text('#!/bin/sh\nexec '+shlex.quote(str(python))+' '+shlex.quote(str(entry))+' "$@"\n')
        launcher.chmod(0o700)
        rows.append(dict(path=str(launcher),sha256=digest(launcher),original=str(entry),original_sha256=digest(entry)))
    return rows


def check_runtime_links(runtime):
    runtime=Path(runtime).resolve();external=[]
    for link in runtime.rglob('*'):
        if not link.is_symlink():continue
        name=link.relative_to(runtime).as_posix();target=link.resolve()
        if target.is_relative_to(runtime):continue
        assert name in ('bin/python','bin/python3','bin/python3.10'), 'unexpected external runtime symlink'
        assert target==Path(DEFAULT_PYTHON).resolve() and target.is_file(), 'base interpreter changed'
        external.append(dict(path=name,target=str(target)))
    assert (runtime/'bin/python').exists()
    return external


def stage(plan_path,root,local_parent='/tmp'):
    job=os.environ.get('SLURM_JOB_ID','');assert job.isdigit(), 'allocated job required'
    root=Path(root);assert not root.exists(), 'preserve staging attempts'
    for name in ('results','analysis','logs'):(root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Node-local asset staging\n\nPreparation only; no scientific result.\n')
    plan_path=Path(plan_path)
    receipt=dict(status='staging',slurm_job_id=job,hostname=socket.gethostname(),uid=os.getuid(),
        plan=str(plan_path),started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    receipt_path=root/'results/locality_receipt.json';write(receipt_path,receipt);began=time.monotonic()
    try:
        plan=json.loads(plan_path.read_text());receipt['plan_sha256']=digest(plan_path)
        assert plan['schema_version']==2 and plan['model_revision']==REVISION and plan['model_id']==MODEL
        assert plan['expected_packages']==EXPECTED and plan['expected_distributions']==DISTRIBUTIONS and plan['maximum_asset_bytes']==80*1024**3
        required=sum(plan[k]['file_bytes'] for k in ('runtime','model'))+20*1024**3
        assert shutil.disk_usage(local_parent).free>=required, 'insufficient node-local storage'
        local=Path(tempfile.mkdtemp(prefix=f'h200_assets_{os.getuid()}_{job}_',dir=local_parent))
        receipt['local_root']=str(local);write(receipt_path,receipt)
        receipts={}
        for kind,destination in (('runtime',local/'runtime'),('model',local/'models'/REVISION)):
            row=plan[kind];assert row['kind']==kind and row['status']=='asset_bundle_built'
            assert Path(row['archive']).stat().st_size==row['archive_bytes']
            receipts[kind]=extract(row['archive'],destination,row['archive_sha256'],plan['maximum_asset_bytes'])
            assert receipts[kind]['source']==row['source'] and receipts[kind]['file_bytes']==row['file_bytes']
            receipt[kind]=receipts[kind];write(receipt_path,receipt)
        runtime=local/'runtime';model=local/'models'/REVISION
        assert digest(model/'config.json')==plan['model_config_sha256']
        external=check_runtime_links(runtime);launchers=make_launchers(runtime,local/'launchers')
        # Metadata comes from the copied environment, without importing CUDA on the login node.
        probe="import sys,json,importlib.metadata as m; print(json.dumps({'prefix':sys.prefix,'executable':sys.executable,'versions':{p:m.version(p) for p in "+repr(list(EXPECTED))+"}}))"
        env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None);env['PYTHONNOUSERSITE']='1'
        actual=json.loads(subprocess.check_output([str(runtime/'bin/python'),'-B','-c',probe],text=True,env=env,timeout=60))
        assert Path(actual['prefix'])==runtime and actual['versions']==DISTRIBUTIONS
        receipt.update(status='node_local_assets_verified',runtime_python=str(runtime/'bin/python'),model_path=str(model),
            model_id=MODEL,model_revision=REVISION,model_config_sha256=plan['model_config_sha256'],
            launchers_dir=str(local/'launchers'),launchers=launchers,external_base_interpreters=external,
            metadata_probe=actual,elapsed_s=time.monotonic()-began,
            scope='Exact package/model asset relocation, not GPU/runtime/numerical qualification.')
        write(receipt_path,receipt)
        exports=dict(H200_LOCAL_RUNTIME_PYTHON=receipt['runtime_python'],H200_LOCAL_MODEL_PATH=str(model),
            H200_LOCAL_LAUNCHERS_DIR=receipt['launchers_dir'],H200_LOCALITY_RECEIPT=str(receipt_path),
            H200_LOCALITY_RECEIPT_SHA256=digest(receipt_path))
        (root/'results/locality.env').write_text(''.join('export '+k+'='+shlex.quote(v)+'\n' for k,v in exports.items()))
        return receipt
    except BaseException as error:
        receipt.update(status='staging_failed',error=repr(error),elapsed_s=time.monotonic()-began);write(receipt_path,receipt)
        from h200_priority_campaign import limitation
        limitation(root,'node_local_staging',repr(error),'results/locality_receipt.json',
            'Verify full archive and each member; no install, precision change or partial-stage fallback',
            'Inspect preserved staging receipt and partial directory; repair storage before a fresh attempt')
        raise


def active_receipt(environ=None):
    env=os.environ if environ is None else environ
    keys=('H200_LOCAL_RUNTIME_PYTHON','H200_LOCAL_MODEL_PATH','H200_LOCAL_LAUNCHERS_DIR','H200_LOCALITY_RECEIPT','H200_LOCALITY_RECEIPT_SHA256')
    if not any(env.get(k) for k in keys):return None
    assert all(env.get(k) for k in keys), 'incomplete local asset environment'
    path=Path(env['H200_LOCALITY_RECEIPT']);assert digest(path)==env['H200_LOCALITY_RECEIPT_SHA256']
    data=json.loads(path.read_text())
    assert data['status']=='node_local_assets_verified' and data['slurm_job_id']==env.get('SLURM_JOB_ID')
    assert data['hostname']==socket.gethostname() and data['uid']==os.getuid()
    for key,field in zip(keys[:3],('runtime_python','model_path','launchers_dir')):
        assert env[key]==data[field] and Path(data[field]).exists()
    assert data['model_revision']==REVISION and data['model_id']==MODEL
    return data


def relocate_model(config,environ=None):
    receipt=active_receipt(environ)
    if receipt is None:return config
    assert config['model_id']==MODEL and config['model_revision']==REVISION, 'model relocation scope mismatch'
    assert config['config_sha256']==receipt['model_config_sha256']
    config=dict(config);config['model_path']=receipt['model_path']
    config['storage_relocation']={k:receipt[k] for k in ('plan_sha256','model_revision','model_config_sha256','model_path')}
    return config


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan');p.add_argument('--runtime-receipt',required=True);p.add_argument('--model-receipt',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('stage');p.add_argument('--plan',required=True);p.add_argument('--root',required=True)
    a=parser.parse_args()
    result=make_plan(a.runtime_receipt,a.model_receipt,a.output) if a.action=='plan' else stage(a.plan,a.root)
    print(json.dumps(result),flush=True)
