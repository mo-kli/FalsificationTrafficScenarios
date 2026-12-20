# Falsifying Motion Plans of Autonomous Vehicles with Abstractly Specified Traffic Scenarios

Moritz Klischat and Matthias Althoff · *IEEE Transactions on Intelligent Vehicles*

[Read the paper on IEEE Xplore](https://ieeexplore.ieee.org/document/9831027) · [Open manuscript, p. 70](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=70) · [Scenario files](scripts/scenario_sampling/specifications) · [Reproduction audit](REPRODUCTION.md)

The search uses reachable sets to constrain other vehicles' motions, then explores their choices with Monte Carlo tree search. The reactive planner controls the ego vehicle.

![Scenario F. Another vehicle cuts in and the ego vehicle moves left toward a leading vehicle.](docs/scenario-f.svg)

*Fig. 1. Evasive cut-in, drawn in the style of [Fig. 10 of the manuscript](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=79). The red ego vehicle moves left as the blue vehicle cuts in. Arrows show longitudinal constraints in metres from the [archived specification](scripts/scenario_sampling/specifications/lane_change/cutting_into_ego_lane.json). Its final interval is [−30, 10] m, whereas the figure in the paper shows [−∞, 10] m. Positions are schematic.*

**Reproduction status.** You can recompute the archived trial statistics below. Full simulation reproduction remains unverified. The [audit](REPRODUCTION.md) documents the B/F label conflict, baseline differences and configuration gaps.

## Check the archived results

Run from the repository root with Python 3.8 or newer. These commands use only the standard library and start no simulations.

```sh
python3 analysis/compare.py
python3 -m unittest discover -s analysis
```

The first command reports every row against Tables III and IV. The tests verify the known discrepancies, the alternate B/F ordering and the scenario roles.

## Install the simulator

When upgrading, rebuild both native extensions with the installation command below. The planner uses C++17 for time-based kinematics and retains the Python reference for comparison.

The recovery environment used Linux x86-64 and Python 3.8. Use a dedicated environment for this historical dependency stack. The [environment file](environment.yml) supplies Boost, cddlib, pybind11 and a compiler. Pip builds the three packages from this checkout.

```sh
conda env create -f environment.yml
conda activate tiv
export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg
python -m pip install --no-build-isolation ./lib/reach ./lib/reactive-planner .
python -m pip check
python lib/reach/test_reach.py
tiv
```

The native tests check forward and backward propagation and input bounds. The last command parses all seven archived inputs and a separately labeled variant, loads their map, and constructs search roots. It does not start a search. The [library notes](lib/README.md) identify the source revisions and optional checker patch. The wheels were tested with an existing scientific Python environment. A fresh Conda solve has not been verified.

## Run one bounded experiment

```sh
tiv F --seed 0 --weight 1.5
```

This runs one rollout with a 60-second alarm. OSQP compiles a solver in a temporary directory on first use in the process. The final stdout line is JSON. A status of `budget` means the requested work finished without finding a falsification. A failed branch may record zero simulation steps.

For a single full trial, explicitly add `--trial`. This enables up to 45 minutes of search. Use a separate process for each seed (0 through 17) and weight (1.2, 1.5 or 1.8). No batch starts automatically. The CLI uses the **appendix** lettering, so the Figure 10 maneuver is `tiv F`.

See [the runner](scenario_generation/experiment.py), [base parameters](config_scenario_generation/scenario_sampling/tiv_experiment_config.py) and [input files](scripts/scenario_sampling/specifications).

## Planner performance

![The median for 13 planner calls went from 206.7 ms to 113.6 ms.](docs/planner-replay.svg)

*Fig. 2. Time for 13 planner and prediction calls per replay of scenario F. Median time fell from 206.7 to 113.6 ms (1.82× speedup). [Recorded timings](benchmarks/measurements/planner-replay.json).*

For one three-rollout search, setup and search took 9.58 s before and 9.47 s after this optimization. OSQP compilation accounted for about 4 s in each process. See the [runtime breakdown and parity checks](benchmarks/README.md#reactive-planner-and-runtime-breakdown) for the full comparison.
