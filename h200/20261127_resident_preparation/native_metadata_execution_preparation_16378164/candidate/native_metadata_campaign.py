"""Bounded metadata-only correctness pilot after a sealed same-job intrusive proof.

Requires promotion and fresh freezing before execution. No timing qualification,
reference substitution, scheduler submission, or source modification occurs.
"""
import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback


def pair_control(original,certificate_path,certificate_sha,root,ports,prefix):
    from h200_native_pd_contract import request_id
    pair=copy.deepcopy(original)
    assert pair['payload_proof'] is True and len(set(ports))==2
    assert all(type(port) is int and 0<port<65536 for port in ports)
    pair.update(payload_proof=False,metadata_control_protocol='native_metadata_control_v1',
                functional_external_review=str(certificate_path),
                functional_external_review_sha256=certificate_sha,
                functional_pair=str(root['functional_pair']),
                shared_directory=str(root['capture']/'shared'),request_prefix=prefix)
    pair.pop('deadline_unix_s',None)
    for role,port in zip(('producer','consumer'),ports):pair['roles'][role]['port']=port
    for index,request in enumerate(pair['requests']):
        request['id']=request_id(prefix+'_'+str(index),pair['host'],ports[0],pair['host'],ports[1])
    return pair


def main(args):
    certificate=json.loads(args.certificate.read_text())
    original_path=args.core/'finite/pair/finite_pair.json'
    original=json.loads(original_path.read_text())
    sessions={role:json.loads((args.core/'finite/pair'/role/'session.json').read_text())
              for role in ('producer','consumer')}
    from native_finite_actor import pair_frozen_guard
    pair_frozen_guard(__file__,sessions)
    from h200_priority_campaign import load,write,sha
    from h200_native_transport_pair import choose_ports,validate_sources
    from h200_native_functional_campaign import copy_role
    from native_actor_inputs import validate
    from native_metadata_certificate import validate as certificate_gate
    from native_finite_pair import run
    assert certificate['status']=='external_functional_review_passed'
    receipts=list((args.core/'results').glob('archive_transfer_*.json'))
    assert len(receipts)==1 and load(receipts[0])['status']=='archive_transfer_verified'
    state=subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=25)
    validate_sources(list(sessions.values()),[load(args.core/'finite/pair'/role/'results/current_process.json')
        for role in sessions],os.environ['SLURM_JOB_ID'],socket.gethostname(),os.getuid(),state)
    cutoff=min(dt.datetime.fromisoformat(s['launch_cutoff']).timestamp() for s in sessions.values())
    assert cutoff-time.time()>900,'complete metadata correctness pilot does not fit'
    root=args.root.resolve();assert root.is_relative_to(args.repository.resolve()/'h200') and not root.exists()
    pair=pair_control(original,args.certificate.resolve(),sha(args.certificate),
        dict(functional_pair=original_path.resolve(),capture=root),choose_ports(),
        'h200_metadata_'+os.environ['SLURM_JOB_ID']+'_'+str(time.time_ns()))
    inputs=validate(pair,sessions['producer'],'producer',sessions['producer']['gpu_uuid'],
                    os.environ['SLURM_JOB_ID'],socket.gethostname())
    admission=certificate_gate(pair,sessions['producer'],inputs)
    for folder in ('results','logs','analysis'):(root/folder).mkdir(parents=True,exist_ok=False)
    for role in sessions:copy_role(args.core/'finite/pair'/role,root/role)
    write(root/'results/certificate_admission.json',admission)
    outcome=dict(status='starting_metadata_pilot',performance_qualified=False,
        clean_decoder_GPU_step_ms=None,primary_J_per_token=None)
    (root/'analysis/report.md').write_text('# Metadata-only native correctness control\n\n'
        'Same-job/source/UUID-pair intrusive certificate admitted. Full outputs, actual transfer, '
        'phase boundaries and owned cleanup require this new capture and external review. '
        'Host spans are not clean GPU step times or deployed goodput.\n')
    try:
        outcome.update(run(root,pair,660,cutoff))
    except BaseException as error:
        outcome.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        write(root/'results/outcome.json',outcome)
        with (root/'analysis/report.md').open('a') as stream:
            stream.write('\nDisposition: '+outcome['status']+'\n')
            if outcome.get('error'):
                stream.write('\nLimitation: '+outcome['error']+'; evidence: results/outcome.json, '
                    'results/finite_pair_supervision.json and per-role process/run logs. '
                    'Tried the same-source intrusive certificate and bounded metadata-only pair. '
                    'Metadata correctness and performance remain unaccepted. Resume only after '
                    'reviewing the first actual failure and a versioned bounded repair.\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('core','certificate','root','repository'):parser.add_argument('--'+key,type=Path,required=True)
    main(parser.parse_args())
