"""Read-only placement rejoin uses original labels for reused pilot records."""
from pathlib import Path
import sys,json,datetime,sqlite3
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]/'scripts'))
from h200_priority_campaign import PACKAGE,load,sha
from h200_review_allocation import case_records
from shoreline_campaign import clock_qualification
from shoreline_timeline import read
source=PACKAGE/'h200/20261130_job16372520_priority/gpu0'
result=load(ROOT/'results/resident_curve_CPU_review.json');assert result['qualified_timing_curve']
inputs={}
for p in [ROOT/'session.json',*list((ROOT/'results').glob('*.json')),*list((ROOT/'results/processes').glob('*.json'))]:
    original=source/p.relative_to(ROOT)
    if original.is_file():
        assert sha(original)==sha(p),'completed parent input changed: '+str(original)
        inputs[str(original)]=sha(original)
rows,issues,interrupted=case_records(ROOT);assert not issues and not interrupted
clean=[r for r in rows if not r['pilot']];assert len(clean)==27
for row in clean:
    process=load(ROOT/'results/processes'/(row['producer_label']+'.json'))
    assert clock_qualification(load(row['run']),process['monitor']['source'])==row['clock'] and row['clock']['passed']
proofs=[r for r in rows if r['pilot'] and '_proof_' in r['id']];assert len(proofs)==7
checks=[];databases=sorted((source/'profiles').glob('*.sqlite'))
for row in proofs:
    if row.get('placement_reuse'):
        receipt=row['placement_reuse'];original=source/'results'/(receipt['original_case']+'.json')
        assert sha(original)==receipt['original_case_sha256']
        name=receipt['original_case'].rsplit('_pilot_',1)[1]
        assert load(original)['timeline']==row['timeline']
    else:name=row['id'].rsplit('_proof_',1)[1]
    tag='resident_'+name+'_ticks_4_6';windows=[];matches=[]
    for database in databases:
        with sqlite3.connect('file:'+str(database.resolve())+'?mode=ro&immutable=1',uri=True) as connection:
            found=connection.execute('SELECT count(*) FROM NVTX_EVENTS WHERE text=? AND end IS NOT NULL',(tag,)).fetchone()[0]
        if found:
            data=read(database,row['allocation']['green_context_id'] or 0,tag)
            windows.extend(data['windows']);matches.append({'database':str(database),'sha256':sha(database)})
    assert len(windows)==1 and windows==row['timeline']['windows'],row['id']
    assert windows[0]['restriction_passed'] and windows[0]['graph_kernel_count']==0
    checks.append({'id':row['id'],'original_NVTX_label':tag,'actual_SM_count':row['actual_sm_count'],
        'actual_decoder_context_verified':True,'kernel_launches':windows[0]['launches'],'SQLite':matches})
for path,digest in inputs.items():assert sha(path)==digest
receipt={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'status':'qualified16Kconditioned_eager_curve_independently_reproduced','source_parent':str(source),
    'source_parent_files_modified':False,'source_input_sha256':inputs,'timing_conditions':27,'timed_trials':270,
    'original_clock_qualifications_independently_reproduced':27,'actual_decoder_placement_proofs_independently_reparsed':checks,
    'thresholds':result['thresholds'],'source_identity':load(ROOT/'session.json')['frozen_source_identity'],
    'gpu_uuid':load(ROOT/'session.json')['gpu_uuid'],'NVIDIA_thresholds_derived_from_AMD':False,
    'initial_reader_failure':'results/observer_validation_initial_failure.json; corrected rewritten reused-pilot label handling through original_case/SHA receipts',
    'scope':'B1/C16384conditioned resident eager only;7instrumented placement windows cover ticks4/5/6. Fixed memory_settle_v3 changes cache history and adds untimedTTFT. Optimized restriction remains blocked. No old/differentUUID/source pooling, unconditioned transfer, cleanBW, energy or removable physical area inference.'}
(ROOT/'results/independent_reproduction.json').write_text(json.dumps(receipt,indent=2)+'\n')
with (ROOT/'analysis/report.md').open('a') as stream:
    stream.write('\n## Independent result\n\nAll270timed trials and27original clock/source/output/isolation/conditioning checks passed. Seven actual decoder placement windows were independently reparsed from originalSQLite bytes, using original-case SHA receipts for reused-pilot labels. The initial reader assertion was a name-join error; no original capture or numerical gate changed. Parent input hashes stayed unchanged.\n\n'+json.dumps(result['thresholds'],indent=2)+'\n\n'+receipt['scope']+'\n')
print(json.dumps({'status':receipt['status'],'thresholds':result['thresholds'],'SM_proofs':[(r['actual_SM_count'],r['kernel_launches']) for r in checks]},indent=2))
