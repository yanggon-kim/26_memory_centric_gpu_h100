# B200 status

Campaign started 2026-12-31. P0 and P1 complete; P2 confirmation running; P3 streaming ceilings measured.

| Priority | State | Evidence |
|---|---|---|
| P0 | Complete. SM restriction `verified-whole-step` through CUDA Graphs; NCU denied | `runs/*-p0/` |
| P1 | Complete for Qwen2.5 1.5B/7B, B1/B8, 1K/4K, 3 engine starts | `analysis/p1_stock.md`, `runs/*-p1/final-*` |
| P2 | Confirmations complete (4 starts per case); output-equivalence control queued | `runs/*-p2/`, `analysis/p2_tuned.md` |
| P3 | Complete: ceilings, breakdown, useful-byte roofline proxy (physical HBM NA) | `analysis/p3_roofline.md`, `runs/*-p3/` |
| P4 | Complete, one start per case | `runs/*-p4/`, `analysis/p4_bandwidth.md` |
| P5 | Complete: request-pattern sweep and decoder recovery | `analysis/p5_requests.md` |
| P6 | Timing, accuracy, long contexts and B32 trace complete; serving repeats running | `runs/*-p6/`, `analysis/p6_*.md` |
| P7 | Energy complete, one start per case; report and plots pending | `runs/*-p7/`, `analysis/p7_energy.md` |
| P8 | Added round: attention KV-split settings above 222 and an external text-only kernel review (Codex); pilots queued | `scripts/p8_stage1.sh` |

One sequential queue, `scripts/queue.sh`, runs `p2_logits`, `p34_all`, `p6_scale` (FP32 logits control, energy, larger models), then `p6_rest`. P2 confirmations are complete: `analysis/p2_tuned.md`. 14B/32B weights live in `/dev/shm/hf` and vanish on reboot.

## Resume

```bash
. b200/scripts/env.sh
nvcc -O3 -std=c++17 -arch=sm_100 b200/scripts/stream_ceiling.cu -lcuda -o build/stream_ceiling
L=$VENV/lib/python3.12/site-packages/nvidia/cu13/lib
nvcc -O3 -std=c++17 -arch=sm_100 -shared -Xcompiler -fPIC b200/scripts/proj_lib.cu -Xlinker $L/libcublasLt.so.13 -Xlinker -rpath=$L -o build/libproj.so
./b200/scripts/p1_final.sh "$(ls -d b200/runs/*-p1)"   # skips finished cells
./b200/scripts/p2_all.sh "$(ls -d b200/runs/*-p2)"     # skips finished cells; delete a partial .jsonl first
python b200/analysis/curves.py b200/runs/*-p1/final-*.jsonl
```

Draft report: `analysis/report.md`. After Phase A completes, an external text-only kernel review follows, with re-measurement of any better kernels.
