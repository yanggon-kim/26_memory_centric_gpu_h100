"""Inspect pinned local compiler sources without importing torch/vLLM or using GPUs."""
import datetime as dt
import ast
from email.parser import Parser
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
SITE=Path('/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/lib/python3.10/site-packages')

def main():
    required={
        'torch/_inductor/config.py':['class trace:', 'TORCH_COMPILE_DEBUG','provenance_tracking_level','INDUCTOR_PROVENANCE','save_real_tensors','debug_dir','fx_graph','ir_post_fusion','output_code'],
        'torch/_inductor/debug.py':['def dump_inductor_provenance_info(', 'inductor_provenance_tracking_node_mappings.json','def set_kernel_post_grad_provenance_tracing(', 'node_schedule.origin_node','node_schedule.origins','get_stack_traces'],
        'vllm/config/compilation.py':['debug_dump_path:', 'inductor_compile_config:', 'cache_dir:', 'compile_cache_save_format:'],
        'vllm/compilation/wrapper.py':['compile_debug_dump_path'],
    }
    sources={}
    for relative,tokens in required.items():
        path=SITE/relative;text=path.read_text();lines=text.splitlines()
        assert all(token in text for token in tokens)
        sources[relative]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            evidence={token:[i for i,line in enumerate(lines,1) if token in line] for token in tokens})
    versions={}
    for name in ('torch','vllm'):
        dist=list(SITE.glob(name+'-*.dist-info'));assert len(dist)==1
        metadata=Parser().parsestr((dist[0]/'METADATA').read_text());versions[name]=metadata['Version']
    # Distribution metadata and imported module versions have different scopes.
    assert versions==dict(torch='2.11.0',vllm='0.22.1')
    module_versions={}
    for name,relative in (('torch','torch/version.py'),('vllm','vllm/_version.py')):
        path=SITE/relative;tree=ast.parse(path.read_text())
        statements=[n for n in tree.body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='__version__' for t in n.targets)]
        assert len(statements)==1
        module_versions[name]=ast.literal_eval(statements[0].value)
        sources[relative]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert module_versions==dict(torch='2.11.0+cu130',vllm='0.22.1')
    result=dict(status='pinned_source_controls_identified_runtime_and_GPU_validation_pending',
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),GPU_execution=False,
        imported_torch_or_vllm=False,versions=module_versions,distribution_versions=versions,sources=sources,
        current_job_changed=False,new_scientific_qualification=False,
        scope='Source inspection only. Debug flags and provenance export code exist in the pinned runtime. Existence does not prove vLLM propagation, nonempty metadata, complete semantic origins, CUDA graph association or acceptable instrumentation intrusion.')
    with (HERE/'results/source_audit.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],versions=versions,GPU_execution=False)))

if __name__=='__main__':main()
