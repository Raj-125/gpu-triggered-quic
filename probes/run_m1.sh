#!/usr/bin/env bash
# M1 decision gate: GPU-authored SQEs on the live io_uring ring (SQPOLL|NO_MMAP).
# Usage: ./run_m1.sh [stress_sends] [repetitions]
set -e
cd "$(dirname "$0")"
export PATH="$PATH:/opt/cuda/bin"
export NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++}"
mkdir -p build

nvcc -O2 -std=c++17 -arch=sm_89 -o build/m1_gpu_sqe m1_gpu_sqe.cu -luring -lpthread

N="${1:-20000}"
REPS="${2:-1}"
pass=0
for i in $(seq 1 "$REPS"); do
    [ "$REPS" -gt 1 ] && echo "#### run $i/$REPS"
    if ./build/m1_gpu_sqe "$N"; then pass=$((pass + 1)); fi
    [ "$REPS" -gt 1 ] && echo
done
[ "$REPS" -gt 1 ] && echo "== $pass/$REPS runs passed =="
[ "$pass" -eq "$REPS" ]
