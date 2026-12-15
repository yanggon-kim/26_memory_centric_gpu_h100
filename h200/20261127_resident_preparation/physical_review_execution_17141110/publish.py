"""Publish accepted external review without checkpointing sealed run inputs."""
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
review_root = PREP / 'physical_review_17141110_budget1024'
review_path = review_root / 'results/review.json'
review = json.loads(review_path.read_text())
assert review['status'] == 'independent1K_physical_prefill_totals_reproduced'
assert review['inputs_unchanged'] and review['complete_physical_prefill_totals_reproduced']
archives = json.loads((PREP / 'terminal_archive_preparation_17141110/results/archives.json').read_text())
assert archives['count'] == 28
assert not subprocess.check_output(['git', '--no-optional-locks', 'diff', '--cached', '--name-only'], text=True).strip()
(HERE / 'analysis').mkdir(exist_ok=True)
(HERE / 'analysis/report.md').write_text('# Independent review execution\n\n'
    'The pinned terminal-only budget1024 reader completed0 and reproduced all three physical pairs. '
    'Exact command and retained log: results/budget1024.json and logs/budget1024.log. '
    'No GPU execution; physical-only acceptance. The separate budget4096 comparison is incomplete.\n')
manifest = PREP / 'results/campaign_progress.json'
with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d = json.loads(manifest.read_text())
    assert '17141110' in d['closed_job_ids']
    d['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    d['R53_closeout'].update(independent_review_complete=True, terminal_archive_complete=True,
                            accepted_budget1024=True, accepted_budget4096=False)
    d['R53_physical_review'] = dict(root=str(review_root.relative_to(REPO)),
        review=str(review_path.relative_to(REPO)), independent_pairs=3,
        status=review['status'], scope=review['scope'], accepted_matrix_contrasts=11,
        remaining_matrix_contrast='C1024 whole/chunk4096; third-pair compiler failure',
        clean_TTFT_qualified=False, physical_HBM_bandwidth_GB_s=None, serving_qualified=False)
    d['R53_terminal_seals'] = dict(count=28,
        evidence='h200/20261127_resident_preparation/terminal_archive_preparation_17141110/results/archives.json',
        strict_destination_member_and_live_tree=True)
    d['next_required_action'] = ('Publish accepted budget1024 physical null control, preserve budget4096 two-pair failure, '
        'inspect frozen NVCC/host compiler and FlashInfer cache behavior before a distinct bounded recovery pilot. '
        'Never mutate or checkpoint the28 sealed terminal inputs. No unchanged GPU retry or overlapping job.')
    manifest.write_text(json.dumps(d, indent=2) + '\n')
    subprocess.run(['git', 'add', '--', str(manifest.relative_to(REPO))], check=True)
root = PREP / 'physical_review_publication_17141110'
(root / 'results').mkdir(parents=True, exist_ok=False)
(root / 'logs').mkdir()
spec = importlib.util.spec_from_file_location('review_publisher', PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
command = ['/usr/bin/python3', '-B', str(REPO / 'scripts/checkpoint_h200.py')]
for path in (review_root, HERE, PREP / 'terminal_archive_preparation_17141110'):
    command += ['--root', str(path)]
command += ['--message', 'H200: independently accepted C1024 budget1024physical control and28strict terminal seals', '--push']
with (root / 'logs/review.log').open('x') as stream:
    import os
    saved = os.dup(1)
    try:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        result = helper.run_tree(command, root / 'results/review.json', timeout_s=600, grace_s=5)
    finally:
        os.dup2(saved, 1)
        os.close(saved)
print(json.dumps({k: result[k] for k in ('status', 'returncode', 'cleanup_complete', 'remaining_pids')}, indent=2))
