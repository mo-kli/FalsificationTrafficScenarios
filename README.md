# Falsifying Motion Plans of Autonomous Vehicles with Abstractly Specified Traffic Scenarios

Moritz Klischat and Matthias Althoff · *IEEE Transactions on Intelligent Vehicles*

[Read the paper on IEEE Xplore](https://ieeexplore.ieee.org/document/9831027) · [Open manuscript, p. 70](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=70) · [DOI 10.1109/TIV.2022.3191179](https://doi.org/10.1109/TIV.2022.3191179)

This repository provides the formal traffic scenario specifications and the implementation of the falsification experiments described in the paper. The system under test (SUT) is the [reactive motion planner](lib/reactive-planner) of the ego vehicle.

## I. Scenario specification and synthesis

An abstract traffic scenario consists of a sequence of scenes. Each scene specifies relations among traffic participants, such as lane occupancy and longitudinal distance. Forward and backward reachability analysis restricts the motions of the surrounding vehicles to those consistent with the specification. Monte Carlo tree search explores the remaining choices to find a failure of the SUT.

![Four scenes of the evasive cut-in. A blue vehicle enters the ego lane. The red ego vehicle moves left and approaches an ochre vehicle.](docs/scenario-f.svg)

*Fig. 1. Specified scenes for the evasive cut-in maneuver. The arrows indicate longitudinal distance constraints in metres. The red vehicle is the SUT. Lane and velocity constraints are omitted. Positions are schematic.*

The illustration uses the [archived specification for scenario F](scripts/scenario_sampling/specifications/lane_change/cutting_into_ego_lane.json). Its final distance interval is [−30, 10] m. [Fig. 10 of the manuscript](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=79) shows [−∞, 10] m and refers to this maneuver as scenario B. The identifiers below follow Table V in the appendix.

**Table I. Scenario specifications.** The number of traffic participants includes the ego vehicle. Each identifier links to the corresponding JSON file.

| Scenario | Participants | Maneuver in the archived specification |
|:---:|:---:|---|
| [A](scripts/scenario_sampling/specifications/onramp/merging_crash_from_behind2.json) | 3 | A vehicle enters the ego lane from the on-ramp between the ego vehicle and a leading vehicle. |
| [B](scripts/scenario_sampling/specifications/onramp/merging_crash_from_behind2_3v.json) | 4 | The merging maneuver of A occurs with an additional vehicle in the left lane. |
| [C](scripts/scenario_sampling/specifications/onramp/merging_crash_from_behind_3v.json) | 4 | A vehicle merges from the on-ramp. The archived file assigns the SUT to the trailing vehicle. |
| [D](scripts/scenario_sampling/specifications/onramp/onramp_merging_frontal_crash.json) | 3 | The ego vehicle merges between two vehicles and approaches the leading vehicle. |
| [E](scripts/scenario_sampling/specifications/lane_change/common_lane_change.json) | 3 | The ego vehicle and a vehicle in the rightmost lane change to the middle lane. |
| [F](scripts/scenario_sampling/specifications/lane_change/cutting_into_ego_lane.json) | 3 | A vehicle cuts in from the left. The ego vehicle changes to the left lane and approaches a leading vehicle. |
| [G](scripts/scenario_sampling/specifications/lane_change/cutting_double_into_ego_lane.json) | 3 | Two vehicles enter the middle lane from opposite sides while the ego vehicle remains in that lane. |

For C, the appendix assigns the SUT to the merging vehicle. The separate [C-appendix specification](scripts/scenario_sampling/specifications/onramp/appendix_c.json) reconstructs that assignment. For E and G, the archived files contain three participants each, whereas Table V lists four.

## II. Experimental setup

The simulator was tested on Linux x86-64 with Python 3.8. The [environment file](environment.yml) specifies the scientific libraries and C++17 toolchain. From the repository root, install the reachability module, reactive planner and experiment package together.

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

The native tests check forward and backward propagation and bounds on the control input. The command `tiv` loads the map and constructs the search tree root for each specification without starting a search. The [dependency notes](lib/README.md) identify the source revisions. The packages were tested in an existing environment. Creation of a fresh Conda environment remains unverified.

## III. Falsification experiments

The following example performs one rollout for scenario F with random seed 0 and exploration weight $c = 1.5$.

```sh
tiv F --seed 0 --weight 1.5
```

A single rollout has a 60-second time limit. OSQP compiles a solver on first use. The final output line reports the outcome, elapsed time, number of rollouts and cumulative simulation steps in JSON. The status `budget` indicates that the search exhausted its allotted rollouts without finding a falsification.

To run one trial with the 45-minute time limit used in the paper, append `--trial`. The experimental design in Table III comprises 18 trials per scenario and exploration weight. The [runner](scenario_generation/experiment.py) accepts seeds 0 through 17 and weights 1.2, 1.5 and 1.8. Each invocation runs one trial. The [configuration](config_scenario_generation/scenario_sampling/tiv_experiment_config.py) retains the recovered parameter values, some of which differ from Table II of the paper.

## IV. Verification of archived results

The [reproduction audit](REPRODUCTION.md) compares the archived trial data with Tables III and IV. All 21 search rows agree when the labels B and F are interchanged. Two baseline counts differ from the published results. Full reproduction by simulation remains unverified.

Run from the repository root with Python 3.8 or newer. These commands use only the standard library and start no simulations.

```sh
python3 analysis/compare.py
python3 -m unittest discover -s analysis
```

The first command reports every row against Tables III and IV. The tests verify the known discrepancies, the alternate B/F ordering and the scenario roles.
