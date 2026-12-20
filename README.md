# Falsifying Motion Plans of Autonomous Vehicles with Abstractly Specified Traffic Scenarios

Research code for [Klischat and Althoff, IEEE Transactions on Intelligent Vehicles](https://ieeexplore.ieee.org/document/9831027) ([open manuscript, p. 70](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=70)).

This repository contains the recovered Python search, scenario specifications, reactive planner, and a standalone C++ implementation of the reachability operations. **The archived trial statistics can be checked immediately. Full simulation reproduction remains unverified.** See the [scenario and results audit](REPRODUCTION.md) for the B/F label conflict, baseline differences and configuration gaps.

## Check the archived results

Run from the repository root with Python 3.8 or newer. These commands use only the standard library and start no simulations.

```sh
python3 analysis/compare.py
python3 -m unittest discover -s analysis
```

The first command reports every row against Tables III and IV. The tests verify the known discrepancies, the alternate B/F ordering and the scenario roles.

## Install the simulator

Upgrading from 0.1.0 requires rebuilding `lib/reach`. The installation command below builds the matching native and Python versions.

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

See the [runtime benchmarks and parity checks](benchmarks/README.md) for a comparison with the first release.
