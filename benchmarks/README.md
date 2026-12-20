# Runtime and numerical parity

The reference is commit `c60318a`. In a cProfile run of five F rollouts after warm-up, actor bounds consumed 35.58 of 49.05 seconds (73%). Within that time, 89,154 graph-tool Bellman–Ford calls took 26.94 seconds. Repeated polygon propagation was a smaller cost. The optimized solver caches the fixed edges of each scene graph and relaxes a small list of edges directly. Each query adds its own interval bounds. The solver preserves the direction of each path calculation to avoid changing floating-point addition order. The C++ geometry and planner are unchanged.

## Measurements

One paired run on Linux with Python 3.8, pinned to CPU 2, one BLAS/OpenMP thread, seed 0 and exploration weight 1.5. Times are wall seconds from setup through the requested root rollouts, excluding module imports. The first rollout includes OSQP compilation. The remaining column excludes setup and that first rollout.

| Scenario | Rollouts | Before | After | Speedup | Remaining before → after |
|---|---:|---:|---:|---:|---:|
| A | 4 | 36.746 | 15.049 | 2.44× | 24.678 → 7.082 |
| F | 6 | 50.015 | 15.450 | 3.24× | 34.141 → 9.913 |

An earlier unpinned pair measured 39.24 → 17.48 s for A and 47.43 → 18.49 s for F. [Raw measurements](measurements) include times, steps and rewards. These small samples assess the selected search paths. They cannot establish speedups for full 45-minute trials or other scenarios.

All timed pairs returned identical per-rollout rewards, status and simulation steps. Separate detailed traces were byte-identical for the first two A and three F rollouts, including selected paths, visits, state inputs, recorded trajectories and polygon vertices. The comparator allows absolute error up to 1e-10 with no relative tolerance for geometric coordinates, states and inputs. It compares all other fields exactly. The differential test checked 4,008 input sets across F and B with exact feasibility and 1e-10 absolute tolerance for interval endpoints. This includes point bounds, near-degenerate intervals and infeasible cases.

## Repeat the checks

Use the simulator environment from the main README. Install graph-tool 2.43 in the comparison environment for the original implementation. The optimized simulator no longer requires graph-tool. Run from the repository root with the desired Python interpreter active.

```bash
export TIV_BASE="$(mktemp -d)"
git archive c60318a | tar -x -C "$TIV_BASE"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s benchmarks
bash benchmarks/run_pair.sh F 3 trace
bash benchmarks/run_pair.sh A 2 trace
taskset -c 2 bash benchmarks/run_pair.sh F 6 time_search
taskset -c 2 bash benchmarks/run_pair.sh A 4 time_search
```

Select an available core if CPU 2 is unavailable. Each script launches separate processes with the requested checkout first on the import path. The default comparison uses three rollouts. A 65-second alarm limits each search. To check the saved measurements without simulating, run the following command in Bash.

```bash
python benchmarks/compare.py benchmarks/measurements/serial-{base,new}-F.json
```
