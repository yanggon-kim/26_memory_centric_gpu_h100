"""Rebuild only the inactive reference adapter from its exact canonical base."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
receipt = HERE / 'results/source_preparation.json'
record = json.loads(receipt.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
source = REPO / record['source']
assert sha(source) == record['base_sha256']
text = source.read_text()
replacements = [
    ('\ndef acquire(', '\n' + (HERE / 'reference_extensions.py').read_text() + '\n\ndef acquire('),
    ('def acquire(root, bases, template, contexts, generated_tokens, cutoff):', 'def acquire(root, bases, template, contexts, generated_tokens, cutoff, *, eager_worker_control=False, workload_files=None):'),
    ('    assert set(bases)==set(roles) and len(contexts)==2 and len(set(contexts))==2', '    assert set(bases)==set(roles) and len(contexts)==2\n    assert type(eager_worker_control) is bool\n    if not eager_worker_control:\n        assert len(set(contexts))==2 and workload_files is None'),
    ('    assert cutoff-time.time()>1020,', '    assert cutoff-time.time()>(1110 if eager_worker_control else 1020),'),
    ('    configs=[reference_config(template,context,generated_tokens) for context in contexts]', '    configs=(eager_control_configs(template,contexts,generated_tokens,workload_files) if eager_worker_control\n        else [reference_config(template,context,generated_tokens) for context in contexts])'),
    ("    write(root/'source_admission.json',source_admission)\n", "    write(root/'source_admission.json',source_admission)\n    preflight=(run_eager_preflight(root,configs,sessions['producer']['python']) if eager_worker_control else None)\n"),
    ("        assert reference['cases'][0]['generated_tokens']==generated_tokens\n", "        assert reference['cases'][0]['generated_tokens']==generated_tokens\n        if preflight is not None:\n            expected=preflight[roles.index(role)]\n            assert reference['cases'][0]['prompt_ids']==expected['prompt_ids']\n            assert reference['cases'][0]['prompt_sha256']==expected['prompt_sha256']\n            assert reference['workload']['file_sha256']==expected['workload_sha256']\n"),
]
for old, new in replacements:
    assert text.count(old) == 1, old
    text = text.replace(old, new, 1)
text += '''\n\nif __name__ == '__main__':\n    import argparse\n    parser=argparse.ArgumentParser(description='Owned frozen CPU input preflight only')\n    parser.add_argument('--eager-preflight-configs',type=Path,required=True)\n    parser.add_argument('--output',type=Path,required=True)\n    args=parser.parse_args()\n    eager_preflight_cli(args.eager_preflight_configs,args.output)\n'''
ast.parse(text)
target = REPO / record['candidate']
assert hashlib.sha256(text.encode()).hexdigest() == record['candidate_sha256'], 'candidate differs; preserve and revalidate'
target.write_text(text)
record.update(helper_sha256=sha(HERE / 'reference_extensions.py'), builder_sha256=sha(Path(__file__)))
receipt.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(status='exact_candidate_rebuilt_no_activation', candidate_sha256=sha(target))))
