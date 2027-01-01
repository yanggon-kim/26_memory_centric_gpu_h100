import json
import os
import subprocess
import sys
import time

import torch

import culib

HERE = os.path.dirname(os.path.abspath(__file__))
# retained fractions 87.5, 75, 62.5, 50, 37.5, 25 % (attainable multiples of 8; 160 and 128 add shader-engine-even points and
# the historical 128-CU anchor on the 304-CU parts)
COUNTS = {304: [304, 264, 224, 192, 160, 152, 128, 112, 80], 256: [256, 224, 192, 160, 128, 96, 64]}
GRID = {304: (224, 152, 128), 256: (192, 128)}      # counts that also run the historical grid-only arm
HEADS = {'1.5B': (12, 2), '7B': (28, 4), '14B': (40, 8), '32B': (40, 8)}


class Out:
    def __init__(self, path):
        self.f = open(path, 'a')

    def __call__(self, kind, **d):
        self.f.write(json.dumps({'kind': kind, 't': time.time(), **d}, default=str) + '\n')
        self.f.flush()


def setup(w, out_path):
    """Environment record, telemetry process, physical CU map. Returns full count, map, telemetry handle."""
    p = torch.cuda.get_device_properties(0)
    full = p.multi_processor_count
    bdf = f'{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0'
    import vllm
    rel = os.path.abspath(f'{HERE}/../../../RELEASE_COMMIT')
    w('env', device=p.name, arch=p.gcnArchName, cus=full, mem=p.total_memory, bdf=bdf, torch=torch.__version__, hip=torch.version.hip, vllm=vllm.__version__,
      host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), release=open(rel).read().strip() if os.path.exists(rel) else None,
      sif=os.environ.get('AMD_VLLM_IMAGE'), sif_sha256=os.environ.get('AMD_VLLM_IMAGE_SHA256'), argv=sys.argv)
    tel = subprocess.Popen([sys.executable, f'{HERE}/telem.py', '--bdf', bdf, '--out', out_path.replace('.jsonl', '.telem.jsonl')])
    rec = culib.rec_buffer()
    cmap, bad = culib.cu_map(full, rec)
    w('cu_map', ok=len(set(cmap.values())) == full, bad=bad, keys=cmap)
    if len(set(cmap.values())) != full:
        raise RuntimeError('incomplete CU map')
    return full, cmap, tel


def tup(x):
    """JSON lists back to tuples."""
    return tuple(tup(y) for y in x) if isinstance(x, list) else x


def proj_json(d):
    return {f'{i}x{o}': list(c) for (i, o), c in d.items()}


def proj_load(d):
    return {tuple(map(int, k.split('x'))): tup(c) for k, c in d.items()}
