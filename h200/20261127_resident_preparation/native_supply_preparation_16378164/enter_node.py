"""Run optional capture with the node-local pinned runtime and one owned UUID."""
import argparse
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_native_functional_campaign import role_environment

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--role',type=Path,required=True)
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--parent',type=Path,required=True)
args=parser.parse_args()
session,_,environment=role_environment(args.role)
assert session['slurm_job_id']==os.environ['SLURM_JOB_ID']
command=[session['python'],'-u',str(HERE/'capture_native.py'),'--root',str(args.root),
         '--session',str(args.role/'session.json'),'--parent',str(args.parent)]
os.execve(session['python'],command,environment)
