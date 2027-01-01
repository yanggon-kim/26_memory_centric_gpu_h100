# B200 status

Campaign started 2026-12-31. P0 to P7 are complete. P8, a second kernel round after an external review, is running.

| Priority | State | Evidence |
|---|---|---|
| P0 | Complete. SM restriction `verified-whole-step` through CUDA Graphs; NCU denied | `runs/*-p0/` |
| P1 | Complete for Qwen2.5 1.5B/7B, B1/B8, 1K/4K, 3 engine starts | `analysis/p1_stock.md`, `runs/*-p1/final-*` |
| P2 | Complete: 4 starts per case, accuracy against FP32 | `runs/*-p2/`, `analysis/p2_tuned.md`, `analysis/p2_accuracy.md` |
| P3 | Complete: ceilings, breakdown, useful-byte roofline proxy (physical HBM NA) | `analysis/p3_roofline.md`, `runs/*-p3/` |
| P4 | Complete, one start per case | `runs/*-p4/`, `analysis/p4_bandwidth.md` |
| P5 | Complete: request-pattern sweep and decoder recovery | `analysis/p5_requests.md` |
| P6 | Complete: timing, accuracy, long contexts, B32/B64 trace, serving (three passes) | `runs/*-p6/`, `analysis/p6_*.md` |
| P7 | Complete: energy (one start per case), report, plots | `runs/*-p7/`, `analysis/p7_energy.md` |
| P8 | Second kernel round: external text-only review (Codex), custom attention kernel, wider cuBLASLt search, re-measurement of 5 cases running. 7B B32: 80 SMs passes (+3.36 [3.06, 4.04] over six starts); 72 SMs passed the first three starts (+4.59) but is inconclusive over nine (+4.81 [4.58, 5.52]); 64 fails (+6.54). 7B B8 done: 80 SMs passes at +2.30 [2.22, 2.79], 72 fails at +5.12 [5.04, 5.62]. 7B B64 done: 88 SMs passes clearly at +3.48 [3.15, 3.55], 80 fails at +5.39. 14B B8 done: 72 SMs passes at +3.66 [3.29, 3.77] over six starts, 64 fails at +6.15. 32B B8 done: 72 SMs passes at +4.10 [3.83, 4.13]. Accuracy and the existing-attention baseline (`analysis/p8_base.md`) done; running: 64 SMs for cases passing at 72 (`scripts/p8_64.sh`) | `external_review/`, `scripts/p8_confirm.sh`, `runs/*-p8/` |

14B/32B weights live in `/dev/shm/hf` and vanish on reboot.

## Resume

```bash
. b200/scripts/env.sh
nvcc -O3 -std=c++17 -arch=sm_100 b200/scripts/stream_ceiling.cu -lcuda -o build/stream_ceiling
L=$VENV/lib/python3.12/site-packages/nvidia/cu13/lib
nvcc -O3 -std=c++17 -arch=sm_100 -shared -Xcompiler -fPIC b200/scripts/proj_lib.cu -Xlinker $L/libcublasLt.so.13 -Xlinker -rpath=$L -o build/libproj.so
nvcc -O3 -std=c++17 -arch=sm_100 -Xcompiler=-fPIC -shared b200/scripts/gqa_lib.cu -o build/libgqa.so
./b200/scripts/p8_confirm.sh                          # skips finished locks and starts; move a partial .jsonl away first
./b200/scripts/p1_final.sh "$(ls -d b200/runs/*-p1)"   # skips finished cells
./b200/scripts/p2_all.sh "$(ls -d b200/runs/*-p2)"     # skips finished cells; delete a partial .jsonl first
python b200/analysis/curves.py b200/runs/*-p1/final-*.jsonl
```

Report: `analysis/report.md`.
