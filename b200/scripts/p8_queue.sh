#!/bin/bash
# P8 in order, one GPU job at a time.
while pgrep -f "^bash b200/scripts/(queue|p6_trace|p6_serving_repeat).sh" >/dev/null; do sleep 3; done
bash b200/scripts/p8_stage3.sh   # isolated attention splits and the reviewer's kernel
bash b200/scripts/p8_stage2.sh   # wider cuBLASLt search
bash b200/scripts/p8_stage1.sh   # attention splits inside the decoder
