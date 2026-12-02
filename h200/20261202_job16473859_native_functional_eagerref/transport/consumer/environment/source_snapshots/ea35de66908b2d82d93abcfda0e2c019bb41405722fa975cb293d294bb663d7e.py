#!/usr/bin/env python3
"""Two-H200 distinct-request native pilot, then an empty reviewed task queue."""
import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import traceback

from h200_priority_campaign import PACKAGE, load, write, publish, limitation, continue_allocation
from h200_native_functional_campaign import copy_role
from h200_sealed_handoff import archive_and_handoff


def core_command(args):
    assert args.preceding_job.isdigit()
    return [sys.executable, PACKAGE/'scripts/h200_native_functional_campaign.py',
            '--context','16384','--reference-engine','eager',
            '--preceding-job',args.preceding_job,'--finite-distinct-first']


def prepare_continuation(core):
    root = core.with_name(core.name+'_continuation')
    assert not root.exists()
    sessions = [load(core/f'gpu{i}/session.json') for i in range(2)]
    assert all(s['slurm_job_id'] == os.environ['SLURM_JOB_ID'] for s in sessions)
    assert len({s['gpu_uuid'] for s in sessions}) == 2
    assert len({s['frozen_source_identity'] for s in sessions}) == 1
    for name in ('environment','results','logs','analysis','control'):
        (root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Post-finite-pilot continuation\n\n'
        'Fresh root for reviewed same-allocation tasks after owned actor cleanup. '
        'No automatic repeat of serving pilots or rejected timing cohorts. '
        'No new measurement or qualification at setup.\n')
    for i in range(2):
        copy_role(core/f'gpu{i}',root/f'gpu{i}')
        for name in ('configs','profiles'):(root/f'gpu{i}'/name).mkdir(exist_ok=True)
    write(root/'environment/admission.json',dict(source_core=str(core),
          job_id=os.environ['SLURM_JOB_ID'],source_identity=sessions[0]['frozen_source_identity'],
          gpu_uuids=[s['gpu_uuid'] for s in sessions],
          scope='Empty queue. Every admitted task independently rechecks allocation, idle UUID and numerical source.'))
    return root, min(dt.datetime.fromisoformat(s['allocation_end']) for s in sessions)


def execute(args):
    job = os.environ['SLURM_JOB_ID']; assert job.isdigit()
    result = None; original = None
    try:
        result = subprocess.run(list(map(str,core_command(args))),check=True)
    except Exception as error:
        original = error
    if args.continue_allocation:
        roots = list((PACKAGE/'h200').glob('*_job'+job+'_native_functional_c16384_eagerref_finite_distinct'))
        if len(roots)==1 and all((roots[0]/f'gpu{i}/session.json').is_file() for i in range(2)):
            root,end = prepare_continuation(roots[0])
            try:
                continue_allocation(root,end,900)
            except Exception as error:
                limitation(root,'finite_continuation',repr(error),'results/failure.json',
                    'Independent supervised continuation after native controller returned',
                    'Review preserved original pilot and owned process state before another case')
                write(root/'results/failure.json',dict(error=repr(error),traceback=traceback.format_exc()))
                if original is None: original=error
            finally:
                write(root/'STATUS.json',dict(status='closed_continuation',
                      preceding_pilot_exit_code=result.returncode if result is not None else None,
                      preceding_pilot_error=repr(original) if original else None,
                      scope='Individual task evidence determines scientific qualification.'))
                try:
                    publish(root,'H200 finite continuation: preserve completed tasks and unresolved cases')
                    archive_and_handoff(root)
                except Exception as error:
                    # Preserve the first failed pilot as the primary exception;
                    # publication/archive failure remains in logs/handoff evidence.
                    if original is None: original=error
                    else: traceback.print_exc()
        else:
            print('CONTINUATION_NOT_ADMITTED: complete session pair missing',flush=True)
    if original is not None: raise original
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preceding-job',required=True)
    parser.add_argument('--continue-allocation',action='store_true')
    execute(parser.parse_args())
