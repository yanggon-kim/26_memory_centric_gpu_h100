"""CPU-only compiler configuration acceptance; explicitly hide all GPU devices."""
import datetime as dt
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import tempfile
import traceback
HERE=Path(__file__).resolve().parent

def main(output):
    faulthandler.enable()
    faulthandler.dump_traceback_later(30,repeat=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    result=dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),GPU_execution=False,
        status='CPU_configuration_probe_started',actual_compilation=False,actual_kernel_mapping=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        import torch
        from torch._inductor import config
        assert torch.__version__=='2.11.0+cu130' and not torch.cuda.is_initialized()
        keys=('trace.enabled','trace.debug_dir','trace.provenance_tracking_level','trace.save_real_tensors',
            'trace.fx_graph','trace.ir_pre_fusion','trace.ir_post_fusion','trace.output_code')
        before={k:getattr(config.trace,k.split('.',1)[1]) for k in keys}
        with tempfile.TemporaryDirectory(prefix='h200_CPU_compiler_config_') as directory:
            settings=dict(zip(keys,(True,directory,1,False,True,True,True,True)))
            with config.patch(settings):
                assert config.trace.enabled is True and config.trace.debug_dir==directory
                assert config.trace.provenance_tracking_level==1 and config.trace.save_real_tensors is False
                assert config.trace.fx_graph and config.trace.ir_pre_fusion and config.trace.ir_post_fusion and config.trace.output_code
                result['inductor_patch_accepted']=True
                result['accepted_settings']=dict(settings,**{'trace.debug_dir':'<unique future node-local debug directory>'})
        after={k:getattr(config.trace,k.split('.',1)[1]) for k in keys}
        assert before==after and not torch.cuda.is_initialized()
        result.update(status='CPU_inductor_config_accepted_no_compilation_or_GPU',settings_restored=True,
            CUDA_initialized_before_or_after=False,torch_version=torch.__version__,
            vllm_propagation_verified=False,
            scope='Only direct TorchInductor configuration patch acceptance/restoration. vLLM propagation, cold compilation, nonempty FX/kernel origins, graph associations and intrusion calibration remain pending.')
    except BaseException as error:
        result.update(status='CPU_config_probe_failed_or_unsupported',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        with output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
        print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    session_path = Path(os.environ['H200_SESSION_CONFIG'])
    assert a.output.resolve().is_relative_to(session_path.parent/'results') and not a.output.exists()
    main(a.output)
