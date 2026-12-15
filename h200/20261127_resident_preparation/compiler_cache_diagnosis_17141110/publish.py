"""Publish bounded diagnostic evidence without activating a recovery job."""
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
summary = json.loads((HERE / 'results/summary.json').read_text())
assert summary['status'] == 'bounded_CPU_diagnostic_complete_GPU_repair_pending'
assert summary['GPU_execution'] is False
assert not subprocess.check_output(['git', '--no-optional-locks', 'diff', '--cached', '--name-only'], text=True).strip()
manifest = PREP / 'results/campaign_progress.json'
with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = json.loads(manifest.read_text())
    data['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    data['R54_compiler_cache_preparation'] = dict(root=str(HERE.relative_to(REPO)),
        status=summary['status'], GPU_execution=False, numerical_source_changed=False,
        original_GPU_failure_reproduced=False, GPU_repair_qualified=False,
        evidence='results/summary.json', prior_accepted_control_preserved=True)
    data['next_required_action'] = summary['next']
    manifest.write_text(json.dumps(data, indent=2) + '\n')
    subprocess.run(['git', 'add', '--', str(manifest.relative_to(REPO))], check=True)
root = PREP / 'compiler_cache_publication_17141110'
(root / 'results').mkdir(parents=True, exist_ok=False)
(root / 'logs').mkdir()
spec = importlib.util.spec_from_file_location('diagnostic_publisher', PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
command = ['/usr/bin/python3', '-B', str(REPO / 'scripts/checkpoint_h200.py'), '--root', str(HERE),
           '--message', 'H200: bounded CPU compiler and FlashInfer cache diagnosis; GPU recovery unqualified', '--push']
with (root / 'logs/diagnostic.log').open('x') as stream:
    import os
    saved = os.dup(1)
    try:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        result = helper.run_tree(command, root / 'results/diagnostic.json', timeout_s=600, grace_s=5)
    finally:
        os.dup2(saved, 1)
        os.close(saved)
print(json.dumps({k: result[k] for k in ('status', 'returncode', 'cleanup_complete', 'remaining_pids')}, indent=2))
