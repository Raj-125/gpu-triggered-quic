#!/usr/bin/env bash
# M3.5: critical-path ablation, 3 modes x {legacy, fence1, full}, rotated order.
# Usage: scripts/run_m35.sh [requests] [reps]
set -euo pipefail
cd "$(dirname "$0")/../gtq"
REQ="${1:-100000}"; REPS="${2:-5}"
OUT=../results/m35; mkdir -p "$OUT"
cargo build --release -q
TAG=$(date +%Y%m%d-%H%M%S)
../feasibility/01_system.sh > "$OUT/env_$TAG.txt" 2>&1 || true
../probes/build/m3x_pingpong 50000 > "$OUT/pingpong_$TAG.txt" 2>&1 || true
./target/release/gtq-bench udp --mode all --opt all --requests "$REQ" --warmup 5000 --reps "$REPS" \
    --cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5 \
    --csv "$OUT/udp_$TAG.csv" | tee "$OUT/udp_$TAG.log"
echo "results: $OUT/udp_$TAG.csv"
