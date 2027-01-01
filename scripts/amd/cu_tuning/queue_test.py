"""Does the number of open CU-masked HSA queues change kernel time on the other queues? (P0 follow-up to job 643728, where
native streams ran ~4x slower than a full-count mask with ~15 masked queues open.) For k masked queues already used once,
time 400 short launches on the native stream, on the first masked queue and on the newest one. About one minute."""
import argparse
import json
import statistics as S

import torch

import culib

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--max', type=int, default=20)
a = p.parse_args()
full = torch.cuda.get_device_properties(0).multi_processor_count
f = open(a.out, 'a')
buf = torch.zeros(1 << 20, device='cuda')
native = torch.cuda.Stream()


def timed(s):
    r = []
    for _ in range(5):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(s)
        for _ in range(400):
            culib.ck(culib.lib.cu_fma(s.cuda_stream, buf.data_ptr(), full, 256, 50))
        e1.record(s)
        torch.cuda.synchronize()
        r.append(e0.elapsed_time(e1) * 1e3 / 400)
    return S.median(r)


st = []
timed(native)
for k in range(a.max + 1):
    d = dict(kind='queues', masked=k, native_us=timed(native))
    if st:
        d.update(first_us=timed(st[0]), newest_us=timed(st[-1]))
    f.write(json.dumps(d) + '\n')
    f.flush()
    print(d, flush=True)
    st.append(torch.cuda.ExternalStream(culib.raw_stream(range(full), full)))
    timed(st[-1])
