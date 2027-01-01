"""Hypothesis test for the slow queues of jobs 643727/643728: a queue is slow when it shares a hardware pipe with a stream
that holds a pending wait (vLLM's async output copy stream). Predicts a period of 4 in queue creation order."""
import argparse
import json

import torch

import culib

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
a = p.parse_args()
full = torch.cuda.get_device_properties(0).multi_processor_count
f = open(a.out, 'a')
waiter = torch.cuda.Stream()
buf = torch.zeros(1024, device='cuda')
culib._burst(waiter, None, buf, full)
for k in range(16):
    s = torch.cuda.ExternalStream(culib.raw_stream(range(full), full)) if k >= 4 else torch.cuda.Stream()
    d = dict(kind='pipe', k=k, type='masked' if k >= 4 else 'native', us=culib.contention(s, waiter, full))
    culib._keep.append(s)
    f.write(json.dumps(d) + '\n')
    print(d, flush=True)
