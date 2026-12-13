"""Terminal-only CPU export of one retained report; no paired-curve admission."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
PREP=ROOT.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],text=True)
 rows=[r.split('|') for r in raw.splitlines() if r.strip()]
 assert len(rows)==4 and {r[0] for r in rows}=={'17061439','17061439.batch','17061439.extern','17061439.0'}
 assert all(r[1]=='COMPLETED' and r[2]=='0:0' for r in rows)
 for folder in ['logs','results/processes','analysis']:(ROOT/folder).mkdir(parents=True,exist_ok=False)
 source=REPO/'h200/20261212_job17061439_native_functional_c4096_eagerref_finite_eager_workers_prefill1K256'
 session=json.loads((source/'session.json').read_text());report=source/'profiles/P4a_prefill_c1024_a0_whole.ncu-rep'
 proc=source/'results/processes/P4a_prefill_c1024_a0_whole.json';process=json.loads(proc.read_text())
 assert process['status']=='complete' and process['exit_code']==0
 assert process['monitor']['publication']['status']=='closed_writer_bytes_verified'
 hashes={str(p):sha(p) for p in [report,proc,source/'session.json']}
 driver=PREP/'prefill_import_repair_preparation_17061439/candidate/prefill1k.py'
 spec=importlib.util.spec_from_file_location('inactive_repaired_CPU_import',driver);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 worker=SimpleNamespace(root=ROOT,hs=SimpleNamespace(environment=lambda:dict(os.environ)))
 command=[str(Path(session['cuda_home'])/'bin/ncu'),'--import',str(report),'--page','raw','--print-units','base','--csv']
 receipt=m.cpu_import(worker,'retained_whole_import',command,180)
 assert receipt['status']=='complete' and receipt['returncode']==0 and receipt['cleanup']['cleanup_complete']
 assert not receipt['cleanup']['remaining_live_pids']
 from h200_ncu_read import parse_csv
 metrics=parse_csv((ROOT/'logs/retained_whole_import.log').read_text(),include_l2=True)
 assert len(metrics)==1
 for values in metrics.values():
  assert values['dram__bytes_read.sum']>0 and values['dram__bytes_write.sum']>=0 and values['lts__t_bytes.sum']>0 and values['gpu__time_duration.sum']>0
 assert all(sha(p)==h for p,h in hashes.items())
 result=dict(status='single_retained_whole_report_CPU_exported_not_comparison_qualified',terminal_accounting=rows,job_id='17061439',acquisition=0,condition='whole',context=1024,source_report=str(report),source_input_sha256=hashes,CPU_import_receipt='results/processes/retained_whole_import.json',import_driver=str(driver),import_driver_sha256=sha(driver),exported_metrics=metrics,GPU_execution=False,paired_comparison_qualified=False,independent_terminal_source_archive_replay_admission=False,clean_TTFT_qualified=False,serving_qualified=False,primary_J_per_token=None)
 (ROOT/'results/recovery.json').write_text(json.dumps(result,indent=2)+'\n')
 (ROOT/'analysis/report.md').write_text('# Retained1K whole report CPU recovery\n\nThe first whole-prompt NCU report was exported successfully by the inactive repaired helper on the login host with CUDA hidden and positive process closure. All original input hashes remain unchanged. This is one unpaired acquisition, not a complete physical comparison. Full terminal/source/archive/reference/replay admission remains pending. Original NameError failure and report remain unchanged.\n')
 print(json.dumps(dict(status=result['status'],metrics=metrics)))
if __name__=='__main__':main()
