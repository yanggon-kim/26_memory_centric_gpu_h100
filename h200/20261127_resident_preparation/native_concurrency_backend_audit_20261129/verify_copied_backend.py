"""Pure CPU reproduction of preserved backend signatures and pool call sites."""
import ast
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
record=json.loads((root/'results/compatibility.json').read_text())
for source,row in record['input_sha256'].items():
    assert hashlib.sha256((root/row['copy']).read_bytes()).hexdigest()==row['sha256']
engine=root/'inputs/p2p_nccl_engine.py'
assert hashlib.sha256(engine.read_bytes()).hexdigest()==record['pinned_engine_sha256']
for key,row in record['signatures'].items():
    clsname,method=key.split('.')
    source=root/'inputs'/Path(row['source']).name
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name==clsname)
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==method)
    assert [a.arg for a in fn.args.args]==['self',*row['positional_parameters']]
    assert fn.lineno==row['line']
cls=next(n for n in ast.parse(engine.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='P2pNcclEngine')
calls=[]
for fn in cls.body:
    if not isinstance(fn,ast.FunctionDef):continue
    for n in ast.walk(fn):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Attribute) and isinstance(n.func.value.value,ast.Name) and n.func.value.value.id=='self' and n.func.value.attr=='pool' and n.func.attr in ('store_tensor','load_tensor','free'):
            calls.append(dict(method=fn.name,operation=n.func.attr,line=n.lineno,call=ast.unparse(n)))
assert calls==record['native_pool_calls']
print(json.dumps(dict(source_hashes_verified=True,signatures=len(record['signatures']),pool_call_sites=len(calls),GPU_validation=False)))
