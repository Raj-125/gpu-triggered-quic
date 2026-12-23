#!/usr/bin/env bash
# M5: GPU-generated UDP payloads (TA feedback). The GPU's output is the packet.
# Usage: scripts/run_m5.sh [rr_requests] [rr_reps] [stream_events] [stream_reps]
# Pinning (Ryzen 9 7945HX, CCD0): driver=2 relay=3 SQPOLL=4 receiver=5
set -euo pipefail
cd "$(dirname "$0")/../gtq"
RRN="${1:-100000}"; RRR="${2:-5}"; SN="${3:-1000000}"; SR="${4:-3}"
OUT=../results/m5; mkdir -p "$OUT"
cargo build --release -q
TAG=$(date +%Y%m%d-%H%M%S)
PIN="--cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5"
../feasibility/01_system.sh > "$OUT/env_$TAG.txt" 2>&1 || true
echo "### gen-RR (GPU-generated payload), 4 modes"
./target/release/gtq-bench gen --mode all --requests "$RRN" --warmup 5000 --reps "$RRR" $PIN \
    --csv "$OUT/gen_rr_$TAG.csv" | tee "$OUT/gen_rr_$TAG.log"
echo "### same-session baseline: CPU-prepared UDP RR, 3 modes"
./target/release/gtq-bench udp --mode all --requests "$RRN" --warmup 5000 --reps 3 $PIN \
    --csv "$OUT/udp_rr_$TAG.csv" | tee "$OUT/udp_rr_$TAG.log"
echo "### gen-stream (GPU emits at its own pace), 4 modes"
./target/release/gtq-bench gen-stream --mode all --events "$SN" --reps "$SR" $PIN --recv-spin \
    --csv "$OUT/gen_stream_$TAG.csv" | tee "$OUT/gen_stream_$TAG.log"
echo "results: $OUT/*_$TAG.csv"
