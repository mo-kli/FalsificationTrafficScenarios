# Reproduction audit

## Which scenario is which?

The letters below follow Table V of the [open manuscript](https://mediatum.ub.tum.de/doc/1705525/1705525.pdf#page=70). The mapping uses the actor with `ego_actor`, its target lane, each scene's `InLanelets` predicates and the terminal `IsBehind` pairs. Several free-text descriptions in the archived files were copied from different examples. In this map, lane index 0 is right, 1 middle and 2 left.

| CLI | Specification | What the file encodes |
|---|---|---|
| A | merging_crash_from_behind2 | Ego 1 follows 3, which merges between 1 and 2. |
| B | merging_crash_from_behind2_3v | Same roles as A, with 4 on the left. |
| C | merging_crash_from_behind_3v | Four vehicles. Actor 3 merges, but the original file makes trailing actor 1 the ego. |
| C-appendix | appendix_c | Explicit reconstruction of C. Moves the ego flag and target lane from 1 to 3, retaining all other predicates and bounds. |
| D | onramp_merging_frontal_crash | Ego 3 merges between 1 and 2 and closes on 2. |
| E | common_lane_change | Ego 3 and actor 1 move from opposite sides to the middle. Actor 2 stays left. Three actors, while Table V lists four. |
| F | cutting_into_ego_lane | Actor 1 cuts in from the left. Ego 3 moves left toward 2. This is the maneuver called B in Figure 10 and the accompanying text. |
| G | cutting_double_into_ego_lane | Ego 3 stays in the middle as 1 and 2 enter from opposite sides. Three actors, while Table V lists four. |

An eighth archived candidate, `merging_crash_from_behind`, gives the merging vehicle the ego role but lacks C's fourth vehicle. The workbook skips that candidate in its A–G export. The other multi-lane examples use different maps or maneuvers. No additional actors were invented for E or G. Terminal intervals describe the target encounters. They do not prove that a simulated collision occurred.

## Archived trials

The workbook `scripts/scenario_sampling/specifications/specification_overview.xlsx` at source revision `33b70b7` contains 18 trial cells per row. [extract.py](analysis/extract.py) exports just those cells, the source identifiers and the recorded mean minutes from the original workbook (requires openpyxl). The [CSV](analysis/trials.csv) uses trial column numbers 1–18. Individual seed IDs were not stored in those cells. The [reference CSV](analysis/paper.csv) records the published values independently.

* The workbook uses positive step counts for successes and −1 for unsuccessful trials. The comparison recomputes counts, means and population standard deviations over successful trials. It rounds the stored aggregate time to one decimal place. Individual runtimes were unavailable.
* With the workbook labels, 15 of 21 rows match. All 21 match if the published search rows B and F are compared with the opposite workbook rows. The Figure 10 description supports that interpretation. The original labels remain in the data.
* Table IV's baseline at weight 1.5 has five matching rows. The trial cells give 3 successes for A and 5 for F, compared with 2 and 4 in print. The baseline uses the workbook order here. There is no verified basis for deleting trials or relabeling these rows. The archived baseline implementation has not been identified.

## Simulator scope

The extraction starts from `scenario-generation` revision `c5ddae0`. The paper settings were recovered from `scripts/scenario_sampling/example_mcts.py`, the TIV configuration and the per-scenario modules. The VS Code launch settings point to development examples. The runner uses 20 choices with rollout budgets 500, 10, 100 and then 50 per remaining choice. It seeds NumPy and Python, stops on a falsification and lets unexpected errors propagate. Its timer includes any solver compilation during search.

Table II gives a 0.35 s synthesis step and 0.175 s replanning cycle. The archived configuration uses 10/35 s and passes that step to the planner. Its sampling ranges also differ from the printed values. The released settings preserve the recovered configuration. The 45-minute limit makes hardware and compiler differences relevant.

Seed 0 at weight 1.5 recorded 2 steps for A and 12 for F in one-rollout checks using the extracted planner, standalone C++ module and public CommonRoad wheels. The C-appendix variant recorded zero steps in an initial check. These checks cover installation and execution only. The 378 search trials, baseline study and runtime scaling study have not been rerun.
