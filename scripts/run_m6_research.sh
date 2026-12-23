#!/usr/bin/env bash
# compare doorbell, receive, and stream options
# Usage: scripts/run_m6_research.sh <stage> [reps] [rr_requests] [events]
#   R  UDP RR, all modes: best vs +fixed, +packed, +bar1, +mirror, +mirror+fixed
#   G  gen RR (GPU payload), all modes: best vs +bar1+fixed, +bar1+fixed+weakst
#   Q  QUIC RR, all modes: best vs +mirror+fixed
#   P  UDP RR with a busy-polling receiver: best vs +mirror+fixed
#   S  gen-stream ablation, all modes: M5 best -> +GRO -> +fixed -> +weakst -> deep ring
#   B  gen-stream S5: + block-parallel generation (one warp per message of a batch)
#   L  gen-stream launch-copy reference (GRO receiver)
#   Z  gen-stream payload sweep with the full M6 configuration
set -euo pipefail
cd "$(dirname "$0")/../gtq"
ST="$1"; REPS="${2:-3}"; RRN="${3:-100000}"; EV="${4:-4000000}"
OUT=../results/m6; mkdir -p "$OUT"
cargo build --release -q
PIN="--cpu-main 2 --cpu-relay 3 --cpu-sq 4 --cpu-recv 5"
B=./target/release/gtq-bench
M3="cpu-send,cpu-uring,gpu-direct"
M5BEST="best+cgate+cpuwake+gso"
FULL="best+cgate+cpuwake+gso+fixed+weakst+blockgen"
case "$ST" in
R) $B udp --mode $M3 --opt best,best+fixed,best+packed,best+bar1,best+mirror,best+mirror+fixed \
     --requests "$RRN" --warmup 5000 --reps "$REPS" $PIN --csv "$OUT/rr_udp.csv" ;;
G) $B gen --mode launch-copy,$M3 --opt best,best+bar1+fixed,best+bar1+fixed+weakst \
     --requests "$RRN" --warmup 5000 --reps "$REPS" $PIN --csv "$OUT/rr_gen.csv" ;;
Q) $B quic --mode $M3 --opt best,best+mirror+fixed --requests "$RRN" --warmup 5000 --reps "$REPS" $PIN \
     --csv "$OUT/rr_quic.csv" ;;
P) $B udp --mode $M3 --opt best,best+mirror+fixed --requests "$RRN" --warmup 5000 --reps "$REPS" $PIN \
     --recv-spin --csv "$OUT/rr_udp_spin.csv" ;;
S) C="--mode $M3 --batch 32 --events $EV --reps $REPS $PIN --recv-spin --csv $OUT/stream.csv"
   $B gen-stream $C --opt $M5BEST --window 1024 --recv-batch 32                                  # S0 M5 best
   $B gen-stream $C --opt $M5BEST --window 1024 --recv-gro                                       # S1 +GRO
   $B gen-stream $C --opt $M5BEST+fixed --window 1024 --recv-gro                                 # S2 +fixed
   $B gen-stream $C --opt $M5BEST+fixed+weakst --window 1024 --recv-gro                          # S3 +weakst
   $B gen-stream $C --opt $M5BEST+fixed+weakst --window 8192 --nslots 1024 --sq-entries 128 --recv-gro ;; # S4 deep
B) $B gen-stream --mode $M3 --batch 32 --events $EV --reps $REPS $PIN --recv-spin --csv $OUT/stream.csv \
     --opt $FULL --window 8192 --nslots 1024 --sq-entries 128 --recv-gro ;;                      # S5 +blockgen
L) $B gen-stream --mode launch-copy --opt best+cgate+gso --batch 32 --window 8192 --nslots 1024 --sq-entries 128 \
     --events 1000000 --reps "$REPS" $PIN --recv-spin --recv-gro --csv "$OUT/stream.csv" ;;
Z) for PW in ${ZSIZES:-64:8192 256:8192 1024:2048 1400:1024}; do
     $B gen-stream --mode $M3 --opt $FULL --batch 32 --payload "${PW%:*}" --window "${PW#*:}" --nslots 1024 \
       --sq-entries 128 --events "$EV" --reps "$REPS" $PIN --recv-spin --recv-gro --csv "$OUT/stream_payload.csv"
   done ;;
*) echo "stage R|G|Q|P|S|B|L|Z"; exit 2 ;;
esac
