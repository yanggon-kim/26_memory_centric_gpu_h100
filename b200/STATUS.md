# B200 status

Campaign started 2026-12-31. P0 and P1 complete; P2 confirmation running; P3 streaming ceilings measured.

| Priority | State | Evidence |
|---|---|---|
| P0 | Complete. SM restriction `verified-whole-step` through CUDA Graphs; NCU denied | `runs/*-p0/` |
| P1 | Complete for Qwen2.5 1.5B/7B, B1/B8, 1K/4K, 3 engine starts | `analysis/p1_stock.md`, `runs/*-p1/final-*` |
| P2 | Projection screens done; locks and fresh-start confirmations running | `runs/*-p2/` |
| P3 | Useful-byte streaming ceilings done; GEMM roofs and step breakdown pending | `runs/*-p3/stream.jsonl` |
| P4-P7 | Not started | |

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
