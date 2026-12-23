#!/usr/bin/env bash
# M4: QUIC request/response (quiche client/server, separate processes),
# three submission modes, pre-staged SEND vs SENDMSG for gpu-direct.
# Usage: scripts/run_m4.sh [requests] [reps]
set -euo pipefail
cd "$(dirname "$0")/../gtq"
REQ="${1:-100000}"; REPS="${2:-5}"
OUT=../results/m4; mkdir -p "$OUT"
cargo build --release -q
if [ ! -f certs/cert.pem ]; then
    mkdir -p certs
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
        -keyout certs/key.pem -out certs/cert.pem -days 3650 -subj /CN=localhost 2>/dev/null
fi
TAG=$(date +%Y%m%d-%H%M%S)
../feasibility/01_system.sh > "$OUT/env_$TAG.txt" 2>&1 || true
./target/release/gtq-bench quic --mode all --opt best,best+sendmsg --requests "$REQ" --warmup 5000 \
    --reps "$REPS" --cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5 --certs certs \
    --csv "$OUT/quic_$TAG.csv" | tee "$OUT/quic_$TAG.log"
echo "results: $OUT/quic_$TAG.csv"
