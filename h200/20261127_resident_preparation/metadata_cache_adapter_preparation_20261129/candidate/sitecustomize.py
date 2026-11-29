"""Opt-in startup only. Invalid declared cache aborts before model imports."""
import os
import sys

if os.environ.get('H200_RUNTIME_METADATA_SPEC'):
    try:
        import json
        from metadata_cache import activate
        _h200_cache=activate(os.environ['H200_RUNTIME_METADATA_SPEC'],
            lambda event:print('H200_METADATA_CACHE '+json.dumps(event),file=sys.stderr,flush=True))
    except BaseException as error:
        print('H200_METADATA_CACHE_REJECTED '+type(error).__name__+': '+str(error),file=sys.stderr,flush=True)
        raise SystemExit(78)
