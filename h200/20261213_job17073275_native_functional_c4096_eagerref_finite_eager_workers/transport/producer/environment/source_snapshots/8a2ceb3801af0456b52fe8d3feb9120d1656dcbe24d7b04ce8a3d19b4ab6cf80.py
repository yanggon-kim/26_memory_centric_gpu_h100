"""Off-allocation production-asset checks; no GPU or numerical qualification."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from h200_locality_assets import extract
from h200_locality_bootstrap import EXPECTED, REVISION, check_runtime_links, make_launchers
from h200_priority_campaign import PACKAGE, limitation, load, sha, write

SOURCE_AT_IMPORT=Path(__file__).read_bytes()


def inspect_weights(model):
    model=Path(model);index=load(model/'model.safetensors.index.json');mapping=index['weight_map']
    assert mapping and all(Path(name).name==name and name.endswith('.safetensors') for name in mapping.values())
    observed={};shards=[];total=0
    for name in sorted(set(mapping.values())):
        path=model/name
        with path.open('rb') as stream:
            prefix=stream.read(8);assert len(prefix)==8
            size=struct.unpack('<Q',prefix)[0];assert 0<size<=64*1024**2
            raw=stream.read(size);assert len(raw)==size;header=json.loads(raw)
        spans=[]
        for tensor,row in header.items():
            if tensor=='__metadata__':continue
            assert tensor not in observed and mapping.get(tensor)==name
            assert row['dtype']=='BF16', 'pinned BF16 weights contain another dtype'
            assert isinstance(row['shape'],list) and all(type(n) is int and n>=0 for n in row['shape'])
            start,end=row['data_offsets'];assert type(start) is int and type(end) is int and 0<=start<=end
            assert end-start==2*math.prod(row['shape']) and end<=path.stat().st_size-8-size
            spans.append((start,end));observed[tensor]=name;total+=end-start
        spans.sort();assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:])), 'overlapping tensor data'
        shards.append(dict(name=name,header_sha256=hashlib.sha256(raw).hexdigest(),tensors=len(spans),bytes=path.stat().st_size))
    assert observed==mapping and total==index['metadata']['total_size']
    return dict(dtype='BF16',tensor_count=len(observed),shard_count=len(shards),tensor_bytes=total,shards=shards,
        scope='CPU header/index consistency on independently byte-verified files; no loaded-model or numerical qualification.')


def main(args):
    assert not os.environ.get('SLURM_JOB_ID'), 'CPU preflight belongs outside a GPU allocation'
    root=args.root.resolve();assert root.is_relative_to(PACKAGE/'h200') and not root.exists()
    for name in ('results','analysis','logs'):(root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Production asset CPU preflight\n\nStorage/runtime preparation only; no GPU or numerical measurement.\n')
    began=time.monotonic();result=dict(status='preparing',kind=args.kind,GPU_allocated=False,
        source_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),receipt=str(args.receipt))
    output=root/'results/preflight.json';write(output,result)
    try:
        receipt=load(args.receipt);assert receipt['status']=='asset_bundle_built' and receipt['kind']==args.kind
        assert Path(receipt['archive']).stat().st_size==receipt['archive_bytes']
        assert 0<receipt['file_bytes']<=80*1024**3
        result.update(asset_receipt_sha256=sha(args.receipt),asset_receipt=receipt)
        local=Path(tempfile.mkdtemp(prefix=f'h200_cpu_asset_{os.getuid()}_',dir='/tmp'))
        target=local/(REVISION if args.kind=='model' else 'runtime')
        result['local_root']=str(local);write(output,result)
        checked=extract(receipt['archive'],target,receipt['archive_sha256'],80*1024**3)
        assert checked['kind']==args.kind and checked['source']==receipt['source'] and checked['file_bytes']==receipt['file_bytes']
        result['extraction']=checked;write(output,result)
        if args.kind=='model':
            assert Path(receipt['source']).name==REVISION
            expected=load(PACKAGE/'h200/20261125_priority_preparation/qwen32b_smoke.json')
            assert sha(target/'config.json')==expected['config_sha256']
            result['weights']=inspect_weights(target)
        else:
            result['external_base_interpreters']=check_runtime_links(target)
            result['launchers']=make_launchers(target,local/'launchers')
            probe="import json,sys; from pathlib import Path; import torch,vllm,transformers,numpy; modules={'torch':torch,'vllm':vllm,'transformers':transformers,'numpy':numpy}; assert not torch.cuda.is_initialized(); assert torch.version.cuda=='13.0'; assert all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix)) for m in modules.values()); print(json.dumps({'prefix':sys.prefix,'versions':{k:m.__version__ for k,m in modules.items()},'module_paths':{k:m.__file__ for k,m in modules.items()},'cuda_initialized':torch.cuda.is_initialized()}))"
            env=os.environ.copy()
            for key in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH','CUDA_INJECTION64_PATH'):env.pop(key,None)
            env.update(CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONPYCACHEPREFIX=str(local/'bytecode'),
                HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1')
            with (root/'logs/CPU_import.log').open('x') as log:
                process=subprocess.run([str(target/'bin/python'),'-u','-c',probe],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
            assert process.returncode==0, 'CPU runtime import failed; inspect preserved log'
            lines=(root/'logs/CPU_import.log').read_text().splitlines()
            actual=json.loads(next(line for line in reversed(lines) if line.startswith('{"prefix":')))
            assert actual['versions']==EXPECTED and Path(actual['prefix'])==target and actual['cuda_initialized'] is False
            result['CPU_import']=actual
        result.update(status='production_asset_CPU_preflight_passed',elapsed_s=time.monotonic()-began,
            scope='Full archive/member hashes and CPU checks only. Temporary verified extraction retained. Fresh node stage, allocated UUID/runtime/full64dualHF/source/isolation/clock gates remain mandatory; no GPU or numerical qualification.')
        write(output,result)
        with (root/'analysis/report.md').open('a') as log:log.write('\nPassed byte verification and '+args.kind+' CPU checks. See results/preflight.json. Fresh allocated-device numerical checks remain mandatory.\n')
        return result
    except BaseException as error:
        result.update(status='CPU_preflight_failed',error=repr(error),elapsed_s=time.monotonic()-began);write(output,result)
        limitation(root,'production_asset_CPU_preflight',repr(error),'results/preflight.json; logs/CPU_import.log',
            'Off-allocation full extraction/member hashes, BF16header/index or isolated local CPUimports; no GPU exposed or original package/model changed',
            'Inspect preserved first failure and temporary extraction before any GPU submission; use a separately versioned bounded repair')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',choices=('runtime','model'),required=True);parser.add_argument('--receipt',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    print(json.dumps(main(parser.parse_args())),flush=True)
