"""Read-only regression against a terminal retained parent; no new GPU evidence."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,time
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
path=HERE/'candidate/h200_closed_worker_admission.py'
s=importlib.util.spec_from_file_location('retained_archive_CPU_check',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
root=REPO/'h200/20261212_job17061439_native_functional_c4096_eagerref_finite_eager_workers'
started=time.monotonic();archive,inputs=m.sealed_parent(root)
assert all(m.sha(path)==digest for path,digest in inputs.items())
result=dict(status='retained_terminal_parent_archive_and_live_tree_reverified',classification='Read-only archive regression; no GPU measurement or new semantic qualification',
    checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_s=time.monotonic()-started,
    prior_terminal_query=dict(command=['timeout','25s','sacct','-n','-P','-j','17061439','-o','JobIDRaw,State,ExitCode'],
        raw='17061439|COMPLETED|0:0\n17061439.batch|COMPLETED|0:0\n17061439.extern|COMPLETED|0:0\n17061439.0|COMPLETED|0:0\n',
        observed_utc='2026-12-13T04:25:21Z',scope='Actual read-only scheduler query immediately before this regression; terminal states copied verbatim from tool output.'),
    archive=archive,live_source_files=len(inputs),inputs_unchanged=True,implementation_sha256=m.sha(path),
    actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,serving_qualified=False)
output=HERE/'results/retained_parent_archive_check.json';assert not output.exists();output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(status=result['status'],elapsed_s=result['elapsed_s'],members=archive['members_verified'],live_source_files=len(inputs))))
