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
review_root = PREP / 'physical_review_17172525_budget4096'
review_path = review_root / 'results/review.json'
review = json.loads(review_path.read_text())
assert review['status'] == 'independent1K_physical_prefill_totals_reproduced'
assert review['inputs_unchanged'] and review['complete_physical_prefill_totals_reproduced']
archives = json.loads((PREP / 'terminal_archive_preparation_17172525/results/archives.json').read_text())
assert archives['count'] == 18
assert not subprocess.check_output(['git', '--no-optional-locks', 'diff', '--cached', '--name-only'], text=True).strip()
(HERE / 'analysis').mkdir(exist_ok=True)
(HERE / 'analysis/report.md').write_text('# Independent review execution\n\n'
    'The pinned terminal-only budget4096 reader completed0 and reproduced all three physical pairs. '
    'The exact reader command is retained in results/execution.json. '
    'No new GPU execution in review; all six fresh budget4096 arms passed independent physical-only review.\n')
manifest = PREP / 'results/campaign_progress.json'
with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d = json.loads(manifest.read_text())
    assert '17172525' in d['closed_job_ids']
    d['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    d['R54_closeout'].update(independent_review_complete=True, terminal_archive_complete=True,
                            accepted_budget4096=True)
    d['R54_physical_review'] = dict(root=str(review_root.relative_to(REPO)),
        review=str(review_path.relative_to(REPO)), independent_pairs=3,
        status=review['status'], scope=review['scope'], accepted_matrix_contrasts=12,
        remaining_matrix_contrast=None,
        clean_TTFT_qualified=False, physical_HBM_bandwidth_GB_s=None, serving_qualified=False)
    d['R54_terminal_seals'] = dict(count=18,
        evidence='h200/20261127_resident_preparation/terminal_archive_preparation_17172525/results/archives.json',
        strict_destination_member_and_live_tree=True)
    d['next_required_action'] = ('All12 physical-prefill controls accepted. Reuse them; at the safe source boundary pull --ff-only and verify required ancestors, then integrate a versioned two-H200 owner/cache/preflight/thermal/deadline protocol and run the prospective consumer pilot. Preserve producer timing, full/restricted worker and loaded-serving priorities; no unchanged joint-clock-failing retry. Never checkpoint the18 sealed inputs.')
    for family in d['families']:
        if family['id'] == 'P4a':
            family['reason'] = 'Twelve independently reviewed physical contrasts: C1024/C8192/C16384/C32704 x whole versus chunk256/1024/4096. Each comparison retains its own3paired acquisitions/source/UUID/history; no pooling. Physical-prefill submatrix complete; cleanTTFT, semantic attribution and independent decoder context/prefix/width sweeps remain unfinished.'
            family['next'] = 'Reuse all12 physical controls. Prioritize two-H200 producer/connector timing and full/restricted workers; remaining cleanTTFT, attribution and serving require separate qualification.'
            family['R54_physical_control'] = dict(job_id='17172525', budget=4096, context=1024, review=str(review_path.relative_to(REPO)), qualified_physical_totals=True, ordinary_TTFT_qualified=False)
        if family['id'] in ('P3b','P5a') and 'active_attempt' in family:
            family['active_attempt'].update(status='current_physical_controls_closed_await_distinct_two_H200_pilot', current_campaign_job=None)
    basis = 'All12 physical-prefill contrasts independently accepted; earlier eager curves, contention and baseline evidence reused within original scopes. CleanTTFT/attribution, producer timing, optimized restriction and loaded serving remain incomplete. No complete priority family.'
    for key in ('progress_estimate','overall_progress_estimate'):
        d[key].update(basis=basis, updated_utc=d['updated_utc'])
    d['progress_estimate']['latest_basis'] = basis
    with (REPO / '.git/h200_limitations.lock').open('a') as limitation:
        fcntl.flock(limitation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (REPO / 'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
            stream.write('\n## 2026-12-15: job17172525 isolated-cache physical recovery accepted\n\nThe fresh single-H200 C1024whole/chunk4096 comparison completed all3paired acquisitions. Independent review '+str(review_path.relative_to(REPO))+' verified full64dualHF, source, replay, counters, process/monitor/thermal closure and strict archive inputs. All18 terminal roots passed destination/member/exact-live-tree checks. The previous job17141110 host-compiler failure remains preserved; per-worker node-localFlashInfer cache plus bounded sampling-extension CPU preflight succeeded here, but the original failure cause is unproven. Both budgets produce one prefill step atC1024: these are null scheduling controls, not multi-chunk speedup evidence. Only selected physicalDRAM/L2totals are accepted; no cleanTTFT, achievedBW, goodput or J/token. Resume two-H200 work through a versioned owner and fresh prospective pilot; do not pool old partial4096pairs or repeat accepted controls.\n')
    manifest.write_text(json.dumps(d, indent=2) + '\n')
    subprocess.run(['git', 'add', '--', str(manifest.relative_to(REPO))], check=True)
root = PREP / 'physical_review_publication_17172525'
(root / 'results').mkdir(parents=True, exist_ok=False)
(root / 'logs').mkdir()
spec = importlib.util.spec_from_file_location('review_publisher', PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
command = ['/usr/bin/python3', '-B', str(REPO / 'scripts/checkpoint_h200.py')]
for path in (review_root, HERE, PREP / 'terminal_archive_preparation_17172525'):
    command += ['--root', str(path)]
command += ['--message', 'H200: independently accepted C1024 budget4096physical control, complete12cell physical matrix and18strict seals', '--push']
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
