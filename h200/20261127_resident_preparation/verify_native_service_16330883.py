"""Observer-only proof/clean-service review for R18; never mutates parent evidence."""
import argparse, datetime as dt, hashlib, json, os, sqlite3, subprocess, sys
from pathlib import Path
PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from h200_review_native_model import verified_process
from shoreline_timeline import read

def proofs(count):
    root=REPO/'h200/20261129_job16330883_priority/gpu1'
    unit=PREP/'native_service_review_16330883';(unit/'profiles').mkdir(parents=True,exist_ok=True);(unit/'results').mkdir(exist_ok=True)
    inputs={}
    def pin(p):
        p=Path(p).resolve();inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
    def load(p):return json.loads(pin(p).read_text())
    session=load(root/'session.json');rows=[]
    for n,sms in list(enumerate((132,112,96)))[:count]:
        label=f'P2a_native_proof_{n:02d}_sm{sms}'
        task=load(root.parent/'control'/(label+'.task.json'));result=load(root.parent/'control'/(label+'.result.json'))
        assert result['status']=='producer_finished' and result['exit_code']==0
        assert result['task_sha256']==inputs[str((root.parent/'control'/(label+'.task.json')).resolve())]
        proof=verified_process(root,label,'shoreline_native.py',session)
        for k in ('process','monitor','log','entry_snapshot','idle_check'):pin(proof[k])
        outer=load(proof['process']);inner=load(root/'results/processes'/(label+'_inner.json'))
        assert inner['status']=='complete' and inner['exit_code']==0 and not inner.get('monitor')
        assert inner['source_freeze_identity']==session['frozen_source_identity']
        log=pin(root/inner['log']);assert inputs[str(log)]==inner['log_sha256']
        cmd=inner['command'];assert cmd[0]=='/usr/bin/env' and str(Path(session['frozen_source_root'])/'scripts/shoreline_native.py') in cmd
        assert cmd[-2:]==['--gpu-uuid',session['gpu_uuid']]
        run=load(root/'runs'/label/'run.json');assert run['status']=='complete' and run['hardware']['uuid']==session['gpu_uuid']
        a=run['allocation'];assert a['actual_sm_count']==sms and len(run['cases'])==1
        c=run['cases'][0];assert c['id']=='stream_512mib' and c['correctness']=='passed' and len(c['trials'])==10
        # Allocation adds request/granularity metadata; stream proof contains
        # the five actual driver observations. Compare every observation.
        assert set(c['stream_proof'])=={'stream_handle','actual_sm_count','green_context_handle','green_context_id','proof_source'}
        assert all(a[k]==v for k,v in c['stream_proof'].items())
        assert 0<len(c['observed_smids'])<=sms and all(0<=x<132 for x in c['observed_smids'])
        assert run['policy']['warmups']==3 and run['policy']['trials']==10
        assert all(outer['script_sha256'][k]==v for k,v in run['source_sha256'].items())
        rep=pin(root/'profiles'/(label+'.nsys-rep'));db=unit/'profiles'/(label+'.sqlite')
        if not db.exists():
            command=[str(Path(session['cuda_home'])/'bin/nsys'),'export','--type=sqlite','--output='+str(db),str(rep)]
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
            started=dt.datetime.now(dt.timezone.utc).isoformat()
            proc=subprocess.run(command,env=env,capture_output=True,text=True,timeout=180)
            (unit/'results'/(label+'_export.json')).write_text(json.dumps({'command':command,'started_utc':started,'returncode':proc.returncode,'stdout':proc.stdout,'stderr':proc.stderr,'GPU_execution':False},indent=2)+'\n')
            assert proc.returncode==0,proc.stderr
        pin(db);timeline=read(db,a['green_context_id'] or 0,'stream_512mib')
        assert timeline['restriction_passed'] and all(w['launches']==1 and w['graph_kernel_count']==0 for w in timeline['windows'])
        timeline['scope']='Instrumented stream_512mib single launch; no clean timing conclusion.'
        for window in timeline['windows']:window['scope']=timeline['scope']
        connection=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
        tables=[r[0] for r in connection.execute("select name from sqlite_master where type='table' and name like '%GREEN%'")];green={t:[dict(zip([x[1] for x in connection.execute('pragma table_info('+t+')')],r)) for r in connection.execute('select * from '+t)] for t in tables};connection.close()
        rows.append({'label':label,'actual_sm_count':sms,'observed_smid_count':len(c['observed_smids']),'timeline':timeline,'green_context_tables':green,'source_isolation_correctness_passed':True,'outer_elapsed_s':outer['elapsed_s'] if 'elapsed_s' in outer else None})
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items())
    result={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':'16330883','gpu_uuid':session['gpu_uuid'],'source_identity':session['frozen_source_identity'],'placement_proofs_passed':count,'rows':rows,'input_sha256':inputs,'all_original_inputs_unchanged':True,'new_GPU_execution':False,'quantitative_service_qualified':False}
    (unit/'results'/f'placement_review_{count}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','input_sha256')}))
    for row in rows:print(json.dumps(row))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--proof-count',type=int,choices=(1,2,3),required=True);a=p.parse_args();proofs(a.proof_count)
