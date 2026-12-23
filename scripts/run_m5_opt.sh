#!/usr/bin/env bash
# compare batching, receiver modes, and payload sizes
# Usage: scripts/run_m5_opt.sh <stage> [events] [reps] [rr_requests]
#   stage A: gen-stream, receiver recvfrom: base -> +cgate -> +cgate+cpuwake
#   stage B: gen-stream, receiver recvmmsg(32): batch {1,8} x {.., +v16}
#   stage C: gen-stream launch-copy reference with recvmmsg(32)
#   stage D: gen-RR gpu-direct variants (v16, lanefence) + payload-size sweep, all modes
#   stage E: gen-stream + UDP GSO (one send per batch), batch {8,32}, recvmmsg(32), window {256,1024}
#   stage F: GSO attribution: same as E best but receiver recvfrom (shows the receiver ceiling)
set -euo pipefail
cd "$(dirname "$0")/../gtq"
ST="$1"; EV="${2:-1000000}"; REPS="${3:-3}"; RRN="${4:-100000}"
OUT=../results/m5; mkdir -p "$OUT"
cargo build --release -q
PIN="--cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5"
B=./target/release/gtq-bench
M3="cpu-send,cpu-uring,gpu-direct"
case "$ST" in
A) $B gen-stream --mode $M3 --opt best,best+cgate,best+cgate+cpuwake --events "$EV" --reps "$REPS" \
     $PIN --recv-spin --recv-batch 1 --csv "$OUT/opt_stream.csv" ;;
B) $B gen-stream --mode $M3 --opt best+cgate+cpuwake,best+cgate+cpuwake+v16 --batch 1,8 --events "$EV" \
     --reps "$REPS" $PIN --recv-spin --recv-batch 32 --csv "$OUT/opt_stream.csv" ;;
C) $B gen-stream --mode launch-copy --opt best --events "$EV" --reps "$REPS" $PIN --recv-spin --recv-batch 32 \
     --csv "$OUT/opt_stream.csv" ;;
D) $B gen --mode gpu-direct --opt best,best+v16,best+lanefence,best+v16+lanefence --requests "$RRN" --warmup 5000 \
     --reps "$REPS" $PIN --csv "$OUT/opt_gen_rr.csv"
   for P in 64 1024 1400; do
     $B gen --mode all --opt best --payload $P --requests "$RRN" --warmup 5000 --reps "$REPS" $PIN \
       --csv "$OUT/opt_gen_rr_payload.csv"
   done ;;
E) for W in 256 1024; do
     $B gen-stream --mode $M3 --opt best+cgate+cpuwake+gso --batch 8,32 --window $W --events "$EV" --reps "$REPS" \
       $PIN --recv-spin --recv-batch 32 --csv "$OUT/opt_stream.csv"
   done ;;
F) $B gen-stream --mode $M3 --opt best+cgate+cpuwake+gso --batch 32 --window 1024 --events "$EV" --reps "$REPS" \
     $PIN --recv-spin --recv-batch 1 --csv "$OUT/opt_stream.csv" ;;
*) echo "stage A|B|C|D|E|F"; exit 2 ;;
esac
