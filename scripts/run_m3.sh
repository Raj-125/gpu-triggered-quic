#!/usr/bin/env bash
# M3: UDP request/response, three submission modes, separate receiver process.
# Usage: scripts/run_m3.sh [requests] [reps]
# Pinning (Ryzen 9 7945HX, CCD0, one physical core each, no SMT siblings):
#   driver=2 relay=3 SQPOLL=4 receiver=5
set -euo pipefail
cd "$(dirname "$0")/../gtq"
REQ="${1:-100000}"; REPS="${2:-3}"
OUT=../results/m3; mkdir -p "$OUT"
cargo build --release -q
TAG=$(date +%Y%m%d-%H%M%S)
../feasibility/01_system.sh > "$OUT/env_$TAG.txt" 2>&1 || true
./target/release/gtq-bench udp --mode all --requests "$REQ" --warmup 5000 --reps "$REPS" \
    --cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5 \
    --csv "$OUT/udp_$TAG.csv" --raw-dir "$OUT/raw_$TAG" | tee "$OUT/udp_$TAG.log"
echo "results: $OUT/udp_$TAG.csv"
