#!/usr/bin/env bash
# Run from the repository root in an environment that can also run c60318a.
set -eu
: "${TIV_BASE:?Set TIV_BASE to the extracted c60318a reference checkout}"
scenario=${1:-F}
rollouts=${2:-3}
mode=${3:-trace}
case "$mode" in
    trace|time_search) ;;
    *) echo "Use trace or time_search" >&2; exit 2 ;;
esac
test -f "$TIV_BASE/scenario_generation/experiment.py"
out=$(mktemp -d)
echo "Recording $mode data in $out"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for version in base new; do
    root=$PWD
    if [ "$version" = base ]; then root=$TIV_BASE; fi
    PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" python "benchmarks/$mode.py" \
        --scenario "$scenario" --seed 0 --rollouts "$rollouts" --output "$out/$version.json"
done
python benchmarks/compare.py "$out/base.json" "$out/new.json"
