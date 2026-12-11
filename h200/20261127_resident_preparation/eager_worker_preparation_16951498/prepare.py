"""Rebuild the unactivated finite-actor candidate from its exact current base."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
receipt = HERE / 'results/source_preparation.json'
record = json.loads(receipt.read_text())
source = REPO / record['source']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source) == record['base_sha256'], 'base changed; preserve and explicitly rebase'
text = source.read_text()
replacements = [
    ('\ndef main(args):\n', '\n' + (HERE / 'green_helpers.py').read_text() + '\n\ndef main(args):\n'),
    ("    assert type(pair['payload_proof']) is bool\n", "    assert type(pair['payload_proof']) is bool\n    decoder_plan = eager_decoder_plan(pair, inputs, args.role)\n"),
    ('    llm=None; nv=None; request_hook=None;', '    decoder_green=None\n    llm=None; nv=None; request_hook=None;'),
    ("    def save(): dump(args.output/'run.json', state)\n", "    if pair.get('eager_decoder_allocation') is not None:\n        state['eager_decoder_allocation_request']=pair['eager_decoder_allocation']\n        state['eager_decoder_control_scope']='all-eager full-device producer; consumer decoder-context functional control only'\n    def save(): dump(args.output/'run.json', state)\n"),
    ('        verify_cuda(torch, args.gpu_uuid)\n', '        verify_cuda(torch, args.gpu_uuid)\n        if decoder_plan is not None:\n            decoder_green=EagerDecoderGreen(decoder_plan,torch,args.output,args.gpu_uuid)\n'),
    ("        engine=llm.llm_engine; assert type(engine.engine_core).__name__=='InprocClient'\n", "        engine=llm.llm_engine; assert type(engine.engine_core).__name__=='InprocClient'\n        if pair.get('eager_decoder_allocation') is not None:\n            state['eager_worker_observed_settings']=observed_eager_worker_settings(engine)\n        if decoder_green is not None:decoder_green.attach(engine)\n"),
    ('        save(); done.set()\n', "        if decoder_green is not None:\n            try:decoder_green.close(state.get('status'))\n            except BaseException as error:state.setdefault('cleanup_errors',[]).append(dict(observer='eager_decoder_green',error=repr(error)))\n        save(); done.set()\n"),
]
for old, new in replacements:
    assert text.count(old) == 1, old
    text = text.replace(old, new, 1)
ast.parse(text)
target = REPO / record['candidate']
target.write_text(text)
if record.get('CPU_test_exit_code') == 0 and sha(target) != record['candidate_sha256']:
    record.setdefault('prior_CPU_checks', []).append(dict(tests=record['CPU_tests'],
        candidate_sha256=record['candidate_sha256'], checked_utc=record['checked_utc']))
    record.update(status='CPU_candidate_changed_pending_revalidation', CPU_tests=None, CPU_test_exit_code=None)
record.update(candidate_sha256=sha(target), helper_sha256=sha(HERE / 'green_helpers.py'),
    builder_sha256=sha(Path(__file__)), last_prepared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
receipt.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(status='candidate_rebuilt_no_activation', candidate_sha256=record['candidate_sha256'])))
