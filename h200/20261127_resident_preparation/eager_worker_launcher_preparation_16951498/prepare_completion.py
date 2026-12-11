"""Build inactive finite-completion adapters from exact queued source bytes."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
declaration = json.loads((HERE.parent/'compiler_cache32K_preparation_16915213/candidate/results/activation.json').read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def build(name, replacements):
    source = REPO/'scripts'/name
    assert sha(source) == declaration['numerical_files']['scripts/'+name]
    value = source.read_text()
    for old, new in replacements:
        assert value.count(old) == 1, old
        value = value.replace(old, new, 1)
    ast.parse(value)
    target = HERE/'candidate'/name
    target.write_text(value)
    return dict(source='scripts/'+name, base_sha256=sha(source),
        candidate=str(target.relative_to(REPO)), candidate_sha256=sha(target))


records = [build('h200_actor_completion.py', [
    ("    assert kind in ('connector','known_data_transport'), 'unknown completion kind'", "    assert kind in ('connector','known_data_transport','native_eager_finite_v1'), 'unknown completion kind'\n    if kind=='native_eager_finite_v1':return ('run.json','eager_worker_capture_gate.json','cleanup.json')"),
    ('\ndef transport_complete(', '\n'+(HERE/'completion_extensions.py').read_text()+'\n\ndef transport_complete('),
    ("    if spec.get('kind')=='known_data_transport' and pid not in seen_owned:", "    if spec.get('kind') in ('known_data_transport','native_eager_finite_v1') and pid not in seen_owned:"),
    ("        assert transport_outputs(spec)<=ready['synchronize_started_unix_ns']\n    else:", "        assert transport_outputs(spec)<=ready['synchronize_started_unix_ns']\n    elif spec.get('kind')=='native_eager_finite_v1':\n        assert process['actor_completion_kind']=='native_eager_finite_v1'\n        assert finite_outputs(spec,ready['actor_pid'])<=ready['synchronize_started_unix_ns']\n    else:"),
]), build('h200_session.py', [
    ('actor_completion=False, transport_completion=False):', 'actor_completion=False, transport_completion=False, finite_completion=False):'),
    ('    if actor_completion or transport_completion:\n        assert not (actor_completion and transport_completion)\n', '    if actor_completion or transport_completion or finite_completion:\n        assert sum(map(bool,(actor_completion,transport_completion,finite_completion)))==1\n'),
    ("        entry='h200_native_transport_probe.py' if transport_completion else 'h200_native_connector_capture.py'", "        entry=('h200_eager_native_capture.py' if finite_completion else\n            'h200_native_transport_probe.py' if transport_completion else 'h200_native_connector_capture.py')"),
    ("        kind='known_data_transport' if transport_completion else 'connector'", "        kind=('native_eager_finite_v1' if finite_completion else\n            'known_data_transport' if transport_completion else 'connector')"),
    ("        if transport_completion:row['actor_completion_kind']=kind", "        if transport_completion or finite_completion:row['actor_completion_kind']=kind"),
    ("    parser.add_argument('--transport-completion', action='store_true')", "    parser.add_argument('--transport-completion', action='store_true')\n    parser.add_argument('--finite-completion', action='store_true')"),
    ('actor_completion=args.actor_completion,transport_completion=args.transport_completion)', 'actor_completion=args.actor_completion,transport_completion=args.transport_completion,\n                  finite_completion=args.finite_completion)'),
])]
path = HERE/'results/completion_preparation.json'
path.write_text(json.dumps(dict(status='CPU_candidate_pending_tests_no_activation',
    candidates=records, GPU_execution=False, activation_allowed=False,
    builder_sha256=sha(Path(__file__)), extension_sha256=sha(HERE/'completion_extensions.py')),indent=2)+'\n')
print(json.dumps(dict(status='completion_candidates_built_no_activation', candidates=len(records))))
