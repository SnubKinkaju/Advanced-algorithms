# Data contract

This file fixes the exact format of the files that go from the campaign to the analysis scripts.
It follows the protocol (`doc/protocol/m3-protocol.tex`) and does not change without telling everyone.

Why it matters: each of us writes an analysis script on the trial CSV, before the real data exist.
If the format is fixed now, the same script runs on the real data without any change.

## Choices

1. **Column names.** We keep the names already used by the code (`time_limit`, `setup_time`, `lower_bound`...).
   The report says "budget" for `time_limit` and "preparation time" for `setup_time`.
2. **One CSV per experiment** (`results/raw/q1a.csv`, `results/raw/q2.csv`...) rather than one large file.
   A restart after a crash only touches one file, and the `experiment` column lets us concatenate them.
3. **Selected subsets and trajectories in a JSON Lines file**, one line per run, since their length varies.

## General rules

- **One row per run, one column per variable, one file per kind of object** (Wickham, *Tidy Data*, 2014).
- **The key of an instance is its name, as given by `read_instance`**, and it is written the same way in every file:
  `scpe1`, `scpclr10`, `scpcyc06`, `sts27`, and `rand_n40_m80_p0.1_s1234` for a generated instance.
  A generated instance is written to `<name>.txt`, so that reading it back gives the same name.
- **No value is stored if it can be computed from other values** (success, gap, overrun...).
  These are computed by the analysis, with the definitions given at the end of this file.
- **A run that did not finish still has a row**, with the reason in `run_status`.
  Its time is still filled, so that censored times can be used.
- CSV files: UTF-8, comma separator, dot as decimal mark, header on the first line.
- An empty cell is allowed only in the cases listed in the tables below.
- Units: seconds for times, megabytes for memory. Booleans are written `1` or `0`.

## Order of the subsets

Shuffle `k` of an instance with `m` subsets uses

```python
perm = numpy.random.default_rng(k).permutation(m)
```

so that subset `j` of the shuffled instance is subset `perm[j]` of the file. Shuffle `0` is the order of the file.
The random generator of the method is seeded with `1000 + k`. The RWLS runs that give $z_{best}$ use shuffle 11 (seed 1011),
which no experiment uses, so that they are independent of the runs they are compared with.

## Files

| File | One row per | Written by | Read by |
|---|---|---|---|
| `results/raw/<experiment>.csv` | run | campaign script | all analysis scripts |
| `results/raw/<experiment>-solutions.jsonl` | run | campaign script | checks, Q5 figure, time to reach the reference, Q4 selector |
| `results/raw/features.csv` | instance | campaign script (Q4) | `analysis/learning.py` |
| `data/instances/folds.csv` | instance | `campaign/make_q4_instances.py`, once, when the 300 additional instances of Q4 are drawn | `analysis/learning.py` |
| `results/raw/environment.json` | campaign | campaign script, once | report (machine, versions) |
| `results/raw/calibration.csv` and `calibration-solutions.jsonl` | calibration run | campaign script | report (stability of the machine) |
| `results/raw/campaign.log` | event (attempt, row, calibration, stop), as JSON lines | campaign script | checks; the campaign script, to find the runs made since the last good calibration |
| `results/raw/invalidated/` | run moved aside | campaign script | checks only, never the analysis |
| `data/instances/manifest.csv` | instance | `campaign/make_instances.py`, once; the 300 additional instances of Q4 are added by `campaign/make_q4_instances.py` when they are drawn | all scripts |
| `data/instances/q4-zone.json` | campaign | `campaign/make_q4_instances.py`, once | report (zone of Q4: success rate of every setting of Q1-A, ranges and seeds of the draw) |
| `data/reference.csv` | instance and type of value | `campaign/make_references.py`, after the reference runs of the benchmarks and halls, after phase 1, then after each stage of phase 2 | all analysis scripts, never the methods |
| `campaign/budgets.json` | budget | by hand, fixed after the pilot | `campaign/make_plan.py`, `campaign/make_phase2.py` |
| `campaign/plans/<plan>.csv` | run to make | `campaign/make_plan.py` (phase 1, one plan per experiment), `campaign/make_phase2.py` (phase 2, stages a, b and c) | campaign script |

Runs of the pilot go to `results/pilot/`, never to `results/raw/`, since they are not used in the report.
Read the run files by their name: `results/raw/` also holds `features.csv`, which is not a run file,
so `results/raw/*.csv` must never be read as a whole.

Runs to make again (a calibration too slow, a bug found by an invalid result) are moved with their solution lines
to `results/raw/invalidated/`, with a column `invalidated_reason`. A `not_run` row decided from a moved run is moved too.

## 1. Runs: `results/raw/<experiment>.csv`

| Column | Type, unit | Empty when | Source |
|---|---|---|---|
| `run_id` | text, unique: the name of the plan without dashes and the row number in the plan, for example `q1a-00042` or `q4extra-00042` | never | campaign script |
| `experiment` | `Q1-A`, `Q1-B`, `Q1-C`, `Q2`, `Q3-B`, `Q3-C`, `Q4`, `Q5`, `reference`, `calibration` | never | plan file |
| `method` | a key of `METHODS` in `registry.py` | never | plan file |
| `instance` | instance name | never | code |
| `family` | `e`, `clr`, `cyc`, `sts`, `generated`, `camera` | never | manifest |
| `n`, `m` | integers | never | code |
| `p` | real | not a generated instance | manifest |
| `density` | real, measured | never | manifest |
| `shuffle` | integer, `0` = order of the file, `k` = shuffle k | never | plan file |
| `seed` | integer, `1000 + shuffle` | never | plan file |
| `time_limit` | seconds | never | plan file |
| `size` | integer | `status` is `none` | code |
| `status` | `optimal`, `feasible`, `none` | `run_status` is not `ok` | code |
| `timed_out` | `1` or `0` | `run_status` is not `ok` | code |
| `stop_reason` | `infeasible`, `memory_limit`, `too_large` (copied from `extra["reason"]`) | the method gives none | code |
| `run_status` | `ok`, `killed`, `crash`, `not_run` | never | campaign script |
| `lower_bound` | integer | the method proves none | code |
| `nodes` | integer | the method does not count nodes | code: `Result.nodes`, or `extra["nodes"]` for brute force |
| `best_time` | seconds, time at which the returned cover was found | the method does not record it | `extra["best_time"]` |
| `lp_time` | seconds, time spent on the LP relaxation inside the method | the method does not compute it (both branch-and-bound versions compute it) | `extra["lp_time"]` |
| `time` | seconds, time of the method only | `run_status` is `not_run` | code |
| `setup_time` | seconds, reading the file and building the masks | `run_status` is `not_run`, or `crash` before the method started | code |
| `base_memory_mb` | megabytes, resident memory of the run process just before the method starts | `run_status` is `not_run`, or `crash` before the method started | campaign script |
| `peak_memory_mb` | megabytes, maximum resident memory of the run process | `run_status` is `not_run` or `killed` | campaign script |
| `valid` | `1` or `0`, result of `verify` | `run_status` is not `ok` | code |
| `error` | text | the run is valid, or `run_status` is `not_run` | code or campaign script |
| `commit` | short hash of the commit | never | campaign script |

Empty cells by `run_status` (this table sums up the column "Empty when" above):

| `run_status` | `size`, `status`, `timed_out`, `stop_reason`, `lower_bound`, `nodes`, `best_time`, `lp_time`, `valid` | `time` | `setup_time`, `base_memory_mb` | `peak_memory_mb` | `error` |
|---|---|---|---|---|---|
| `ok` | as given by the method (`size` empty only when `status` is `none`) | filled | filled | filled | filled only if `valid` is `0` |
| `killed` | empty | filled (time until the stop) | filled | empty | filled |
| `crash` | empty | filled (time until the error, 0 if the error came before the method started) | filled if the method started | filled if measured | filled |
| `not_run` | empty | empty | empty | empty | empty |

Values of `run_status`:

- `ok`: the process ended normally (the method may have reached its time limit, see `timed_out`);
- `killed`: the process was still running 60 s after the end of its time limit, and the campaign script stopped it;
- `crash`: the process raised an error, written in `error`;
- `not_run`: the run was skipped by the rule for skipping larger sizes. The row exists, the result columns are empty.

These values are inspired by the `runstatus` of ASlib (Bischl et al., 2016), with three differences:
`killed` plays the role of `timeout`, running out of memory is written in `stop_reason` (`memory_limit`)
instead of a `memout` status, and `not_run` is our rule for skipping larger sizes.

Experiment `reference`: the runs made only to get reference values, that is HiGHS with 300 s
and RWLS with 60 s for $z_{best}$. They go to `results/raw/reference.csv` and are never compared with the other runs.

Notes:

- The code returns `size = 0` when `status` is `none`. The campaign script writes an empty cell instead,
  so that nobody computes a gap with a size of 0.
- Names inside `extra` that the campaign script reads. Use exactly these names.
  - `best_time`: every method that records it, including both branch-and-bound versions.
  - `trajectory`: RWLS, simulated annealing and branch and bound v2.
  - `reason`: copied to `stop_reason`.
  - `nodes`: brute force, which keeps its nodes there instead of in `Result.nodes`.
  - `lp_time`: both branch-and-bound versions.
- The memory used by a method is `peak_memory_mb - base_memory_mb`. `base_memory_mb` includes the instance and its masks,
  which are the same for every method on one instance.
- Memory is in MB, 1 MB being $2^{20}$ bytes. Both columns come from `getrusage`: `base_memory_mb` is the peak resident
  memory of the run process at the end of the setup, `peak_memory_mb` the peak at the end of the method.

## 2. Solutions: `results/raw/<experiment>-solutions.jsonl`

One JSON object per line:

```json
{"run_id": "q2-00007", "selected": [3, 17, 42], "trajectory": [[0.01, 61], [0.35, 58], [2.10, 57]]}
```

- There is one line for each run with `run_status` `ok`, and no line for the other runs, which have no cover.
  A run with `status` `none` has `"selected": []`, and `"trajectory": []` for the methods that record one.
- `selected`: indices of the chosen subsets, starting at 0, **always in the order of the file**.
  For a shuffled run, the campaign script converts each index `j` returned by the method to `perm[j]`.
  A cover can then be checked without knowing the shuffle.
- `trajectory`: each improvement of the best cover, as `[time in seconds, size]`, the first point being the first cover found.
  Only for RWLS, simulated annealing and branch and bound v2.

## 3. Instances: `data/instances/manifest.csv`

| Column | Type | Empty when |
|---|---|---|
| `instance` | instance name | never |
| `file` | path from the root of the repository | never |
| `family` | as in the runs | never |
| `group` | `q1a`, `q1b`, `q3c`, `q4-extra`, `benchmark`, `camera` | never |
| `block` | identifier of the block, for grouped cross-validation in Q4 | never |
| `n`, `m` | integers | never |
| `p` | real | not a generated instance |
| `seed` | generator seed | not a generated instance |
| `density` | real, measured on the instance | never |

`block`:

- for Q1-A and Q1-B, the setting $(n, m/n, p)$, for example `q1_n40_r2_p0.1`.
  The settings that exist in both experiments ($n \in \{10, 20\}$, $m = 2n$, $p = 0.2$) give one block each,
  with the instances of both experiments, so that similar instances are never split between training and test;
- for the 300 additional instances of Q4, the block number, for example `q4_b07`. The 10 instances of a block
  share $(n, m, p)$; each ratio $m/n \in \{1, 2, 4\}$ is given to 10 of the 30 blocks;
- for Q3-C, the setting, for example `q3c_n500_r2_p0.02`;
- the family for the benchmarks, and `camera` for Q5.

## 4. Folds for Q4: `data/instances/folds.csv`

| Column | Type | Empty when |
|---|---|---|
| `instance` | instance name | never |
| `fold` | integer from 1 to 5 | never |

- One row per generated instance of Q4 (groups `q1a`, `q1b` and `q4-extra`).
- All the instances of one block have the same fold.
- Written once, with a fixed seed, when all the instances of Q4 exist, that is after the 300 additional
  instances are drawn and before any model is trained. Every model of Q4 is evaluated on these folds,
  as ASlib does with its cross-validation file, so that all selectors are compared on the same splits.
- Assignment: the blocks of Q1 first, then the additional blocks, each in a random order (seed 5); each block
  goes to the fold that holds the fewest instances so far. The folds then have nearly the same size, and each
  holds instances of Q1 and additional instances.
- The file is kept with the instances, since it depends on them only. It is not in `results/raw/`:
  the campaign script reads every CSV file of that folder as runs, except `calibration.csv` and `features.csv`.

## 5. Reference values: `data/reference.csv`

| Column | Type | Empty when |
|---|---|---|
| `instance` | instance name | never |
| `type` | `optimal`, `best_known`, `lp_bound` | never |
| `value` | integer | never |
| `source` | text: a reference key of the protocol such as `wang2021`, the `run_id` of the run that gives the value, or for `lp_bound` `highs` or `regular_lp_value` | never |

- At most one row per instance and type. An instance never has both `optimal` and `best_known`.
- `lp_bound` is $\lceil z_{LP} \rceil$, computed with a tolerance of $10^{-6}$, and exists for every instance.
- Written for the benchmarks and the camera halls at the start of the campaign, after the runs of the experiment
  `reference` on these instances and before any other run, then completed after Q1, Q3-C and Q4
  for the generated instances, before the analysis of each question starts.
- The methods never read this file (rule already in `CONTRIBUTING.md`).
- Which value, in this order (the first that applies): a proof by HiGHS; a published proof; a proof by one of
  our exact methods (status `optimal`, an overrun included); a cover of the size of `lp_bound`; a published value
  without proof; otherwise the smallest cover of any run of the campaign ($z_{best}$), the separate RWLS run of
  60 s (experiment `reference`, shuffle 11) first on a tie. Every run with `run_status` `ok` and a cover counts,
  in every experiment.
- `make_references.py` stops if two proofs disagree, if a cover is smaller than the value, or if `lp_bound`
  is above a cover. A generated instance appears once it has a run; every instance of Q1 and Q3-C has one
  after phase 1.

## 6. Features for Q4: `results/raw/features.csv`

Computed on the campaign machine, since the probe depends on the speed of the machine.

| Column | Meaning |
|---|---|
| `instance` | instance name |
| `n`, `m`, `m_over_n`, `density` | size, and density taken from the manifest |
| `size_min`, `size_mean`, `size_max`, `size_std` | sizes of the subsets; standard deviations are those of the population (divided by the number of values) |
| `freq_min`, `freq_mean`, `freq_max`, `freq_std` | number of subsets covering each element |
| `unique_elements` | number of elements covered by a single subset |
| `counting_bound` | $\lceil n / \max_j \lvert S_j \rvert \rceil$ |
| `greedy_size`, `greedy_ratio` | greedy size, and greedy size divided by the counting bound |
| `probe_nodes` | nodes explored by a separate run of branch and bound v2 with a budget of 0.1 s |
| `probe_status` | `ok`, or `presolved` if the probe already proves the optimum (as in ASlib) |
| `feature_time` | seconds needed to compute all the features, counted in the budget of the selector; it starts after reading the file and building the masks, like the time of a run |
| `commit` | short hash of the commit |

The features script runs greedy itself, instead of reading the greedy run of Q1, because the time of greedy
is part of `feature_time`.

## 7. Values computed by the analysis, never stored

Everyone uses these definitions, so that all sections give the same numbers. They are implemented once,
in `src/setcover/results.py`, which every analysis script uses instead of its own copy. A case that this
section does not settle raises an error in that module: the contract is then completed.

- **Kinds of methods.** Exact: `brute_force`, `dp_bottom_up`, `dp_memoized`, `branch_and_bound`,
  `branch_and_bound_v2`. Heuristics: `greedy`, `greedy_random`, `greedy_clean`, `rwls`, `simulated_annealing`.
  Reference only: `highs`.

- **Reference** $z_{ref}$: the `optimal` value if it exists, otherwise the `best_known` value. The LP bound is never used as $z_{ref}$.
  An instance with neither is an error, except in the pilot, where its gap $g$ is left empty.
- **Gap**: $g = (\text{size} - z_{ref}) / z_{ref}$. **Gap to the LP bound**: $g_{LB} = (\text{size} - LB) / LB$.
- **Overrun**: `time > time_limit + 1`.
- **Success** (exact methods): `run_status = ok`, `status = optimal` and no overrun.
- **Failure**: any run with `run_status` in `ok`, `killed`, `crash` that is not a success.
  A `not_run` row is neither a success nor a failure: it is left out of the success rates.
- **Usable cover**: `run_status = ok`, a cover (`status` is not `none`) and `valid = 1`.
- **Runs of a heuristic with an overrun**: their cover is not used. They do not reach the reference,
  and they are left out of the sizes, the gaps and the mean time. Their number is reported.
  For an exact method, an overrun only means that the run is not a success.
- **Reaching the reference**: a usable cover (and no overrun for a heuristic) with at most $z_{ref}$ subsets.
- **Time to reach the reference**: the time of the first point of `trajectory` whose size is at most $z_{ref}$.
  For a method without trajectory (the three greedy versions, branch and bound v1), it is `time`.
- **Memory used by a method**: `peak_memory_mb - base_memory_mb`.
- **Selector of Q4** (simulated from the runs of 10 s): with $t_f$ = `feature_time`, the chosen method has the budget $10 - t_f$.
  If `probe_status` is `presolved`, the instance counts as proved. Otherwise, a proof counts if `status = optimal`
  and `time` $\le 10 - t_f$, and if there is no proof, the cover is the last point of `trajectory` at a time $\le 10 - t_f$.
  If no point is that early, the selector has no cover on this instance, and the rule "No cover" of the protocol applies.
  This reading of a run of 10 s is exact for branch and bound v2 only if its LP relaxation ended before
  $0.2\,(10 - t_f)$, the share of the budget it would have had with a budget of $10 - t_f$. The analysis checks
  `lp_time` $< 0.2\,(10 - t_f)$ on every instance and reports the instances where it does not hold.
- **Runs of a randomized method on one instance** are averaged before any test (the unit is the instance),
  over the runs with a usable cover. The number of these runs is reported with the mean. If none of them has
  a usable cover, the instance has no value for this method, and the rule "No cover" of the protocol applies.
  The runs of an exact method on two orders are never averaged: the rule of each question says which order it uses.
  The run of greedy on the file order is never averaged with its runs on shuffles 1 to 10: it measures the effect of the order.
