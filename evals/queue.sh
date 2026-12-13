#!/usr/bin/env bash
# Run eval configurations one at a time, unloading models in between.
set -u
cd "$(dirname "$0")/.."
run() {
  name="$1"; shift
  uv run --group eval python -m evals.unload_all
  echo "=== $(date +%T) $name: $*"
  uv run --group eval python -m evals.run_local "$@" > "evals/data/run-$name.log" 2>&1
  echo "=== $(date +%T) $name done: $(grep -c ' ok$' evals/data/run-$name.log) ok, $(grep -c 'Error\|invalid' evals/data/run-$name.log) errors"
}
while read -r name args; do
  [ -z "$name" ] || [[ "$name" == \#* ]] && continue
  # shellcheck disable=SC2086
  run "$name" $args
done < "${1:-evals/queue.txt}"
