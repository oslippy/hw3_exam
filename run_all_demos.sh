#!/usr/bin/env bash
# Прогнати всі демонстрації послідовно. Вивід кожної зберігається в results/<назва>.log.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-.venv/bin/python}
mkdir -p results
run() {
    local log=$1; shift
    echo "=== $* ($(date +%H:%M:%S)) ==="
    "$PY" -u "$@" > "results/$log.log" 2>&1
    echo "=== $log exit=$? ($(date +%H:%M:%S)) ==="
}
rm -f trajectory.json
run demo_react         demo_react.py
run demo_hitl          demo_hitl.py
run demo_persistence   demo_persistence.py
run demo_rag           demo_rag.py
run demo_plan_execute  demo_plan_execute.py
"$PY" -m pytest -v > results/pytest_output.txt 2>&1
echo "=== pytest exit=$? ==="
