"""Independent login-CPU input check; never a model or frozen GPU reference."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tarfile
import traceback

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
INPUTS=HERE.parent/'eager_worker_launcher_preparation_16951498'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for folder in ('results','analysis'):(HERE/folder).mkdir(exist_ok=False)
    state=dict(status='starting',GPU_execution=False,model_evaluation=False,
        scope='Independent CPU tokenizer/input check. Does not replace frozen staged-runtime preflight, model correctness or actual GPU qualification.')
    def save():(HERE/'results/preflight.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        plan_path=REPO/'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        assert sha(plan_path)=='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
        plan=json.loads(plan_path.read_text());model=Path(plan['model']['source'])
        assert model.name==plan['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        # Uncompressed tar seeks past weights; only read its small manifest.
        with tarfile.open(plan['model']['archive'],'r:') as archive:
            manifest_bytes=archive.extractfile('_H200_ASSET_MANIFEST.json').read()
        assert hashlib.sha256(manifest_bytes).hexdigest()==plan['model']['manifest_sha256']
        manifest=json.loads(manifest_bytes);checked=[]
        for row in manifest['entries']:
            if row['type']=='file' and row['bytes']<=32*1024**2:
                path=model/row['path'];assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
                checked.append(dict(path=str(path),sha256=row['sha256'],bytes=row['bytes']))
        assert {'tokenizer.json','tokenizer_config.json','config.json'}<={Path(r['path']).name for r in checked}
        import torch
        assert not torch.cuda.is_initialized()
        import transformers
        from transformers import AutoTokenizer
        assert transformers.__version__=='4.57.6' and torch.__version__=='2.11.0+cu130'
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False,use_fast=True)
        rows=[]
        for i in (0,1):
            path=INPUTS/'inputs'/f'request{i}.json'
            historical=INPUTS/'historical_inputs/version_before_stock_parser_repair'/path.name
            current=json.loads(path.read_text());prior=json.loads(historical.read_text())
            assert current['version']=='representative_text_v1' and current['texts']==prior['texts']
            assert len(current['texts'])==1
            ids=tokenizer.encode(current['texts'][0],add_special_tokens=False)
            old_ids=tokenizer.encode(prior['texts'][0],add_special_tokens=False)
            assert ids==old_ids and len(ids)>=4096
            prompt=[ids[:4096]]
            rows.append(dict(input=str(path.relative_to(REPO)),input_sha256=sha(path),historical_sha256=sha(historical),
                text_sha256=hashlib.sha256(current['texts'][0].encode()).hexdigest(),encoded_tokens=len(ids),
                prompt_ids=prompt,prompt_sha256=hashlib.sha256(struct.pack('<'+'q'*4096,*prompt[0])).hexdigest(),
                metadata_repair_changed_tokens=False))
        assert rows[0]['prompt_ids']!=rows[1]['prompt_ids']
        assert not torch.cuda.is_initialized()
        assert all(sha(Path(row['path']))==row['sha256'] for row in checked)
        state.update(status='CPU_pinned_tokenizer_complete_distinct_C4096_inputs_verified',
            checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),CUDA_initialized=False,
            model_revision=plan['model_revision'],model_config_sha256=sha(model/'config.json'),
            asset_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),tokenizer_files=checked,rows=rows,
            python=sys.executable,transformers=transformers.__version__,torch=torch.__version__,
            tokenizer_class=type(tokenizer).__name__,transformers_module_sha256=sha(transformers.__file__),
            whole_weight_archive_rehashed=False,weights_read=False)
        (HERE/'analysis/report.md').write_text('# Independent CPU tokenizer preflight\n\nPinned manifest and small model/tokenizer files verified against their hashes. Two fixed documents yield complete distinct4096-token prefixes. Metadata version repair leaves every token unchanged. CUDA remains uninitialized; no model weights or model outputs are evaluated. The full65GBweight archive was not rehashed; only the pinned small asset manifest was read by seeking through its uncompressed tar. Frozen staged-runtime preflight and unchanged model correctness gates remain mandatory.\n')
    except BaseException as error:
        state.update(status='failed_CPU_input_preflight',error=repr(error),traceback=traceback.format_exc());raise
    finally:save()
    print(json.dumps(dict(status=state['status'],encoded_tokens=[r['encoded_tokens'] for r in state['rows']],
        prompt_sha256=[r['prompt_sha256'] for r in state['rows']],CUDA_initialized=False)))


if __name__=='__main__':main()
