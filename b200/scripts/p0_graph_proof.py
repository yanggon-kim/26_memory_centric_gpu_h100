"""P0 diagnostic: are all captured decode kernels bound to the restricted context? Untimed."""
import json, sys, torch
from engine import Bench, Variant
if __name__ == "__main__":
    out = sys.argv[1]
    b = Bench("Qwen/Qwen2.5-1.5B-Instruct")
    print("ASYNC", b.async_scheduling)
    f = open(out, "w"); ref = None
    for v in [Variant("native"), Variant("sm148", 148), Variant("sm112", 112), Variant("sm72", 72), Variant("sm8", 8)]:
        b.add(v); nodes = v.nodes
        b.trial(8, 1024); r = b.trial(8, 1024)
        ref = ref or r["tokens"]
        rec = dict(variant=v.name, granted=v.granted, nodes=nodes, replays=r["replays"], batches=r["gpu_batches"], tokens_match=r["tokens"] == ref)
        f.write(json.dumps(rec) + "\n"); f.flush(); print("PROOF", json.dumps(rec))
