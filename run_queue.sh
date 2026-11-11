#!/usr/bin/env bash
# Run a queue of experiments one after the other.
#
# Usage:  ./run_queue.sh queue.txt [log_dir]
#
# Each non-empty line of queue.txt not starting with '#' has the form
#     <directory> | <command>
# where <directory> is relative to this repository, e.g.
#     dataset_experiments | python run.py --config cauchy --split val --tag A1 -- --no-plot -s "PnP-IPA[lamb=[30,60]]"
#     single_image_experiments | python run.py --config gaussian_low -- --no-plot
# Every command writes its own log in <log_dir> (default: queue_logs/<date>), and
# check_results.py is run on each parquet of the dataset benchmark. A failing
# command does not stop the queue.
set -u

QUEUE="${1:?usage: ./run_queue.sh queue.txt [log_dir]}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${2:-$ROOT/queue_logs/$(date +%Y-%m-%d_%Hh%M)}"
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/summary.txt"

n=0
while IFS= read -r line || [ -n "$line" ]; do
    [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
    n=$((n + 1))
    dir="$(echo "${line%%|*}" | xargs)"
    cmd="$(echo "${line#*|}" | sed 's/^ *//')"
    log="$LOG_DIR/$(printf '%02d' "$n").log"

    echo "[$(date '+%F %T')] #$n START ($dir) $cmd" | tee -a "$SUMMARY"
    (cd "$ROOT/$dir" && bash -c "$cmd") < /dev/null > "$log" 2>&1
    status=$?

    check=""
    parquet="$(grep -o '\[parquet = [^]]*\]' "$log" | head -1 | sed 's/\[parquet = \(.*\)\]/\1/')"
    if [[ "$dir" == "dataset_experiments" && -n "$parquet" && -f "$ROOT/$dir/$parquet" ]]; then
        (cd "$ROOT/$dir" && python check_results.py "$parquet") < /dev/null >> "$log" 2>&1
        check=" | check_results exit $?"
    fi
    echo "[$(date '+%F %T')] #$n END exit $status$check | log $log" | tee -a "$SUMMARY"
done < "$QUEUE"

echo "Queue finished: $n commands. Summary in $SUMMARY"
