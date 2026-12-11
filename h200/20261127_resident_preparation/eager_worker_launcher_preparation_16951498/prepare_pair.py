"""Rebuild an opt-in inactive profiled pair controller from exact queued bytes."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
declaration = json.loads((HERE.parent/'compiler_cache32K_preparation_16915213/candidate/results/activation.json').read_text())
source = REPO/'scripts/native_finite_pair.py'
assert sha(source)==declaration['numerical_files']['scripts/native_finite_pair.py']
value = source.read_text()
replacements = [
    ('\ndef run(root, pair, timeout, cutoff):', '\n'+(HERE/'pair_extensions.py').read_text()+'\n\ndef run(root, pair, timeout, cutoff, *, profile_eager=False):'),
    ('    assert 0<timeout<=660 and cutoff-time.time()>timeout+60', '    assert type(profile_eager) is bool\n    assert 0<timeout<=660 and cutoff-time.time()>timeout+(480 if profile_eager else 60)'),
    ('    metadata_admission=None', "    if profile_eager:\n        from h200_eager_native_capture import scope, PROTOCOL\n        assert pair.get('eager_worker_profile')==PROTOCOL\n        assert pair.get('finite_completion_protocol')=='native_eager_finite_v1'\n        for role in sessions:scope(pair,inputs[role])\n    metadata_admission=None"),
    ("                state['commands'][role]=command;save()", "                if profile_eager:\n                    (subroot/'profiles').mkdir(exist_ok=False)\n                    command=eager_profile_command(command,sessions[role],subroot)\n                state['commands'][role]=command;save()"),
    ("                assert process['source_freeze_identity']==sessions[role]['frozen_source_identity']", "                assert process['source_freeze_identity']==sessions[role]['frozen_source_identity']\n                if profile_eager:\n                    from h200_actor_completion import verify as verify_completion\n                    samples=[json.loads(line) for line in Path(process['monitor']['source']).read_text().splitlines() if line.strip()]\n                    verify_completion(process,samples,sessions[role])"),
    ("            state.update(status=reviewed['status'],", "            if profile_eager:\n                state['profiles']={role:export_eager_trace(root/role,sessions[role],cutoff) for role in sessions}\n            state.update(status=reviewed['status'],"),
]
for old,new in replacements:
    assert value.count(old)==1,old
    value=value.replace(old,new,1)
ast.parse(value)
target=HERE/'candidate/native_finite_pair.py';target.write_text(value)
(HERE/'results/pair_preparation.json').write_text(json.dumps(dict(status='CPU_candidate_pending_tests_no_activation',
    source='scripts/native_finite_pair.py',base_sha256=sha(source),candidate=str(target.relative_to(REPO)),
    candidate_sha256=sha(target),builder_sha256=sha(Path(__file__)),extension_sha256=sha(HERE/'pair_extensions.py'),
    GPU_execution=False,activation_allowed=False),indent=2)+'\n')
print(json.dumps(dict(status='profiled_pair_candidate_built_no_activation',candidate_sha256=sha(target))))
