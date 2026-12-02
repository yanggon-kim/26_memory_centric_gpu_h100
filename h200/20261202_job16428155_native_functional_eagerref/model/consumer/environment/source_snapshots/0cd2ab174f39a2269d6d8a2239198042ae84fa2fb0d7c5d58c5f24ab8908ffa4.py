#!/usr/bin/env python3
"""Verified node-local runtime, then resident-first campaign without reinstall."""
import datetime as dt
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from h200_priority_campaign import PACKAGE, write, publish, limitation
from h200_locality_bootstrap import active_receipt

RUNTIME_CHECK = "import torch,vllm,transformers,numpy,os,sys; from pathlib import Path; assert torch.__version__=='2.11.0+cu130'; assert vllm.__version__=='0.22.1'; assert transformers.__version__=='4.57.6'; assert numpy.__version__=='2.2.6'; assert torch.version.cuda=='13.0'; assert torch.cuda.device_count()==2; assert all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix)) for m in (torch,vllm,transformers,numpy)); print(torch.__version__,vllm.__version__,transformers.__version__,numpy.__version__,torch.version.cuda); print([(str(torch.cuda.get_device_properties(i).uuid),torch.cuda.get_device_properties(i).name,torch.cuda.get_device_properties(i).multi_processor_count) for i in range(2)])"


def validate_scope(arguments):
    assert all(flag in arguments for flag in ('--core-first','--eager-first','--resident-first','--prior-kv-pilot'))
    assert not any(flag in arguments for flag in ('--bootstrap','--worker','--session','--root'))


def main(arguments):
    validate_scope(arguments)
    job = os.environ['SLURM_JOB_ID']; assert job.isdigit()
    locality = active_receipt(); assert locality is not None
    assert Path(sys.executable).resolve() == Path(os.environ['H200_LOCAL_RUNTIME_PYTHON']).resolve()
    state = subprocess.check_output(['scontrol','show','job','-o',job],text=True,timeout=25)
    fields = dict(item.split('=',1) for item in state.split() if '=' in item)
    assert fields['JobState'] == 'RUNNING' and fields['UserId'].endswith('('+str(os.getuid())+')')
    assert fields['NodeList'] == socket.gethostname().split('.')[0]
    assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    end = dt.datetime.fromisoformat(fields['EndTime']).astimezone()
    assert end.timestamp()-900-time.time() >= 3600, 'complete resident cohort startup budget does not fit'
    root = PACKAGE/'h200'/f'{dt.datetime.now():%Y%m%d}_job{job}_resident_local_entrypoint'
    root.mkdir(exist_ok=False)
    for name in ('environment','results','logs','analysis'):(root/name).mkdir()
    (root/'analysis/report.md').write_text('# Node-local resident-first runtime gate\n\nExact archive relocation and current CUDA/runtime validation only; no scientific measurement inferred. Resident16KSMcurve first, independent fresh serving pilot on spare if explicitly requested. All new quantitative cases retain original gates.\n')
    write(root/'environment/locality_receipt.json',locality)
    write(root/'environment/slurm.json',{'raw':state,'arguments':arguments,'remaining_before_cutoff_s':end.timestamp()-900-time.time()})
    started=time.monotonic()
    try:
        with (root/'logs/runtime_check.log').open('x') as stream:
            result=subprocess.run([sys.executable,'-u','-c',RUNTIME_CHECK],stdout=stream,stderr=subprocess.STDOUT,timeout=600)
        write(root/'results/runtime_check.json',{'exit_code':result.returncode,'elapsed_s':time.monotonic()-started})
        assert result.returncode == 0, 'current allocated runtime check failed'
        publish(root,'H200 resident-first: node-local runtime and exact versions validated before numerical campaign')
    except BaseException as error:
        limitation(root,'resident_local_runtime',repr(error),'logs/runtime_check.log',
            'Exact local archive receipt plus mandatory torch/vLLM/Transformers/NumPy/CUDA/device/module-origin checks before campaign',
            'Preserve failed stage; no resident numerical producer launched')
        publish(root,'H200 resident-first: preserve failed local runtime gate')
        raise
    command=[sys.executable,'-u',str(PACKAGE/'scripts/h200_priority_campaign.py'),'--cuda',os.environ['CUDA_HOME'],*arguments]
    return subprocess.run(command,check=True)


if __name__ == '__main__': main(sys.argv[1:])
