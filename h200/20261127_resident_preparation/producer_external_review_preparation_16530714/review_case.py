"""Terminal-only producer review; original roots remain byte-identical."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
JOB='16530714'
NUM='199e840985ab8df83af4000f60b4b269ca5f2e663426fd6d26fabf7cbcd01a3e'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def terminal():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    rows=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==JOB]
    assert len(rows)==1 and rows[0][1].split()[0].rstrip('+') in TERMINAL,'parent must be terminal'
    return rows[0]

def snapshot(root):
    return {str(p.resolve()):digest(p) for p in root.rglob('*') if p.is_file() and not p.is_symlink()}

def sealed_snapshot(root,proof):
    inputs=snapshot(root)
    receipt=json.loads((REPO/proof['receipt']).read_text())
    manifest=json.loads(Path(receipt['source_manifest']).read_text())
    for entry in manifest['files']:
        path=str((root/entry['path']).resolve())
        assert inputs[path]==entry['sha256'],'local sealed input differs from archive manifest: '+path
    return inputs

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def verify_source_epoch(declaration):
    expected=declaration['files']
    assert declaration['complete_source_identity']==NUM
    assert hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()==NUM,'source declaration identity mismatch'
    actual={str(p.relative_to(REPO)):digest(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert actual==expected,'reader numerical epoch changed'

def verify(root,kind):
    parent=terminal();root=root.resolve()
    assert root.is_relative_to(REPO/'h200') and '_job'+JOB+'_' in root.name
    assert root.name.endswith('_'+kind)
    declaration=json.loads((HERE/'results/source_declaration.json').read_text())
    verify_source_epoch(declaration)
    original=json.loads((HERE/'results/reader_derivation.json').read_text())
    assert digest(HERE/'pilot_reader.py')==original['pilot_reader_sha256']
    assert digest(REPO/original['canonical_source'])==original['canonical_source_sha256']
    assert digest(REPO/'scripts/h200_review_producer_quant.py')==original['portable_checker_source_sha256']
    archive_module=load_module('r29_archive_verifier',HERE.parent/'allocation_closeout_16473859/review.py')
    own_archive=archive_module.verify_archive(root)
    manifest=root/'results'/('captures.json' if kind=='pilot' else 'acquisitions.json')
    captures=json.loads(manifest.read_text())['captures'];assert captures
    inputs=sealed_snapshot(root,own_archive);external=set();devices={}
    for capture in captures:
        base=Path(capture['base']);session=json.loads((base/'session.json').read_text())
        assert session['slurm_job_id']==JOB and session['frozen_source_identity']==NUM
        role='consumer' if capture['role']=='consumer' else 'producer'
        if role in devices:assert devices[role]==session['gpu_uuid']
        else:devices[role]=session['gpu_uuid']
        pair_path=base.parent/'pair.json' if capture['condition']=='native' else base/'pair.json'
        pair=json.loads(pair_path.read_text());assert pair['context']==16384 and pair['generated_tokens']==64
        certificate=Path(pair['functional_CPU_review']);core=certificate.parents[2]
        assert core.name.endswith('_native_functional_c16384') and '_job'+JOB+'_' in core.name
        external.add(core)
    assert len(devices)==2 and len(set(devices.values()))==2
    prerequisite_archives=[]
    for core in sorted(external):
        proof=archive_module.verify_archive(core);prerequisite_archives.append(proof);inputs.update(sealed_snapshot(core,proof))
    if kind=='pilot':
        reader=load_module('r30_pure_pilot_reader',HERE/'pilot_reader.py');result=reader.review(root)
        recorded=json.loads((root/'results/producer_timing_CPU_review.json').read_text())
        qualified=False
    else:
        import h200_review_producer_quant as reader
        import numpy as np
        assert np.__version__=='2.2.6'
        result=reader.review(root);recorded=json.loads((root/'results/producer_quant_CPU_review.json').read_text())
        qualified=result['performance_qualified']
    assert json.loads(json.dumps(result))==recorded,'independent result differs from recorded comparison'
    assert all(digest(Path(path))==value for path,value in inputs.items()),'original review inputs changed'
    return dict(status='recorded_review_independently_reproduced',kind=kind,parent=parent,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id=JOB,source_identity=NUM,gpu_roles=devices,
        result=result,performance_qualified=qualified,original_inputs_unchanged=True,input_sha256=inputs,
        verified_archive=own_archive,verified_prerequisite_archives=prerequisite_archives,
        original_run_metadata_changed=False,scope='Conditioned producer host timing only; pilot never qualifies3x10. Ordinary producer penalty, clean GPUdecoder steps, end-to-end goodput, physicalBW and primaryenergy remain separate.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--kind',choices=('pilot','quant'),required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    assert output.is_relative_to(HERE.parent) and not output.is_relative_to(args.root.resolve())
    result=verify(args.root,args.kind)
    with output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print({k:result[k] for k in ('status','kind','performance_qualified','original_inputs_unchanged')})
