#!/usr/bin/env bash
# ===================================================================
# pydeax verification runner (Linux / Mac / git-bash)
# Runs all 4 verification layers + agreement matrix report.
#
# Usage:  ./scripts/verify.sh [layer]
#   layer: 1, 2, 3, 4, all (default), quick, agreement
# ===================================================================
set -e

LAYER=${1:-all}
cd "$(dirname "$0")/.."

echo
echo "===================================================================="
echo "  pydeax verification harness"
echo "===================================================================="
echo

case "$LAYER" in
    quick)
        echo "--- QUICK CHECK (V4 paper replication, ~5s) ---"
        python -m pytest tests/test_published_values.py -v --tb=short
        ;;
    1)
        echo "--- V1: Golden baselines (~30s) ---"
        python -m pytest tests/test_baseline_matrix.py -q --tb=line
        ;;
    2)
        echo "--- V2: Mathematical invariants (~30s) ---"
        python -m pytest tests/test_invariants.py -q --tb=line
        ;;
    3)
        echo "--- V3a: Generating scipy/HiGHS reference baselines ---"
        python cross_validation/independent_solver.py
        echo
        echo "--- V3b: Cross-validation pydeax vs scipy (~10s) ---"
        python -m pytest tests/test_cross_validation.py -q --tb=line
        echo
        echo "--- V3c: Multi-solver consistency (~15s) ---"
        python -m pytest tests/test_multi_solver.py -q --tb=line
        ;;
    4)
        echo "--- V4: Published-paper replication (~5s) ---"
        python -m pytest tests/test_published_values.py -v --tb=short
        ;;
    agreement)
        echo "--- Generating consolidated agreement matrix ---"
        python cross_validation/independent_solver.py
        python cross_validation/agreement_report.py
        echo
        echo "Open this file in your browser:"
        echo "  cross_validation/agreement_matrix.html"
        ;;
    all)
        echo "--- V4: Published-paper replication ---"
        python -m pytest tests/test_published_values.py -v --tb=short
        echo
        echo "--- V2: Mathematical invariants ---"
        python -m pytest tests/test_invariants.py -q --tb=line
        echo
        echo "--- V3a: Generating scipy reference ---"
        python cross_validation/independent_solver.py
        echo
        echo "--- V3b: Multi-solver consistency ---"
        python -m pytest tests/test_multi_solver.py -q --tb=line
        echo
        echo "--- V3c: Cross-validation vs scipy ---"
        python -m pytest tests/test_cross_validation.py -q --tb=line
        echo
        echo "--- V1: Golden baselines (slowest) ---"
        python -m pytest tests/test_baseline_matrix.py -q --tb=line
        echo
        echo "--- Agreement matrix ---"
        python cross_validation/agreement_report.py
        echo
        echo "===================================================================="
        echo "  ALL FOUR VERIFICATION LAYERS PASSED"
        echo "===================================================================="
        echo "  Open cross_validation/agreement_matrix.html in your browser"
        echo "  for a colour-coded summary of pydeax vs every reference solver."
        echo "===================================================================="
        ;;
    *)
        echo "Unknown layer: $LAYER"
        echo "Valid layers: 1, 2, 3, 4, all, quick, agreement"
        exit 2
        ;;
esac
