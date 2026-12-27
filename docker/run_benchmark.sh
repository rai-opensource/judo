#!/usr/bin/env bash
# Upstream `benchmark` command, ended by this script once the tables are printed.
#   docker/run_benchmark.sh                                as shipped
#   docker/run_benchmark.sh task=leap_cube optimizer=ps    as shipped, started with another pair (hydra overrides)
#   docker/run_benchmark.sh switch                         with the task switch repaired, the paper's three tasks only
# With "switch", the copy inside the container is changed: BenchmarkerNode sets active_pair before comparing with it,
# so as shipped it never asks for another task or optimizer; here the new pair is compared with the previous one.
set -euo pipefail
if [ "${1:-}" = "switch" ]; then
    shift
    sed -i -e 's/^\( *\)self.active_pair = (task_name, optimizer_name)$/\1previous = self.active_pair or (None, None)\n&/' \
           -e 's/if task_name != self.active_pair\[0\]:/if task_name != previous[0]:/' \
           -e 's/if optimizer_name != self.active_pair\[1\]:/if optimizer_name != previous[1]:/' \
           -e 's/self.task_keys = .*/self.task_keys = ["cartpole", "cylinder_push", "leap_cube"]/' judo/app/benchmark.py
    grep -nE 'previous|self.task_keys =' judo/app/benchmark.py
fi
work="$(mktemp -d)"
cd "$work"
timeout "${BENCH_TIMEOUT:-600}" benchmark "$@" > log.txt 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null && ! grep -q 'Benchmarking complete' log.txt; do sleep 2; done
kill "$pid" 2>/dev/null || true
grep -vE 'Sim step|node.spin' log.txt
grep -q 'Benchmarking complete' log.txt
