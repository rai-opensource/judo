#!/usr/bin/env bash
# Upstream test suite with two workers (upstream default: eight).
set -euo pipefail
exec pytest -n=2 -rsx "$@"
