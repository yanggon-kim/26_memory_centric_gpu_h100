"""Publish R36 reviews and sealed-input receipts without rewriting run roots."""
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent
sys.path.insert(0,str(PREP/'dose50_prefill32k_preparation_16673999/candidate'))
from publication import run_tree

assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
selected=[PREP/'results'/n for n in ('campaign_progress.json','allocation_started_16698221.json','allocation_staging_16698221.json')]
base=REPO/'h200/20261206_job16698221_paired_pipeline'
for suffix in ('','_competition','_prefill_traffic'):
    root=Path(str(base)+suffix)
    selected+=list((root/'results').glob('archive_*.json'))
    for name in ('STATUS.json','analysis/report.md','results/worker_outcome.json','results/limitations.jsonl'):
        if (root/name).exists():selected.append(root/name)
    selected+=list((root/'results').glob('preemption_original_*.json'))
subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
command=['/usr/bin/python3','-B',str(REPO/'scripts/checkpoint_h200.py')]
for name in ('pipeline_review_16698221','source_epoch_preservation_14424_16698221',
             'allocation_closeout_16698221','queue_watch_16698221'):
    command+=['--root',str(PREP/name)]
command+=['--message','H200 R36: qualify 4K eager contention; preserve preempted 32K captures and verified archives','--push']
run_tree(command,HERE/'results/publications/review_publication.json',timeout_s=900)
