# Contributing

## Adding a method

1. Create one file per method in `src/setcover/methods/`, for example `greedy.py`.
2. The file exposes one function:

   ```python
   def solve(inst: Instance, time_limit: float, rng: np.random.Generator) -> Result:
   ```

3. Register it in `src/setcover/registry.py`.
4. Add your tests in `tests/test_<method>.py` and run `pytest` before pushing.

`src/setcover/methods/trivial.py` is a minimal template that follows all the rules below.

## Rules for every method

- Indices start at 0: elements are `0..n-1`, subsets are `0..m-1`.
- Instance files are read only through `setcover.io.read_instance`.
- Never modify the instance. To reduce it, build a new one with `make_instance`.
- Randomness comes only from the `rng` argument. Do not call `random.seed` or `np.random.seed`.
- Compute `deadline = time.perf_counter() + time_limit` at the start and check it in the main loop. When it is reached, return the best cover found so far with `timed_out=True`.
- `status` is `"optimal"` only if optimality is proved, `"feasible"` for a valid cover without proof, `"none"` if no cover was found.
- Set `lower_bound` when the method proves one.
- Method-specific parameters are keyword arguments with default values, for example `def solve(inst, time_limit, rng, t0=10.0)`.
- Do not measure the running time inside `solve`: the experiment runner does it.
- Never read `data/reference.csv`.
- Do not print inside `solve`.

## Data format

- The format of every file written by the campaign and read by the analysis is fixed in `doc/data-contract.md`.
- Every campaign or analysis script follows it.
- Do not change it without telling everyone.

## Campaign

- The scripts that produce the inputs of the campaign are in `campaign/`. Run them from the root of the repository, for example `python -m campaign.make_instances --check`.
- `make_instances.py` writes the generated instances and `data/instances/manifest.csv`. The instances are written once and committed. Never regenerate them: use `--check` to verify them.
- `make_references.py` writes `data/reference.csv` from `data/benchmarks/literature.csv`, `data/benchmarks/certificates.jsonl` and every run of `results/raw/`. Run it after phase 1 and after each stage of phase 2; it stops if a run contradicts a value (two proofs that disagree, a cover below an optimum).
- `make_plan.py` writes the plans in `campaign/plans/` from `campaign/budgets.json`. Budgets are changed in that file, never in the code.
- Phase 2 follows phase 1, in this order, each step committed before the next:
  1. `python -m campaign.make_q4_instances` draws the 300 additional instances of Q4 in the zone read from the runs of Q4, and writes `data/instances/q4-zone.json` and `data/instances/folds.csv` (once; `--check` compares with a new build);
  2. `python -m campaign.make_references`, then `python -m campaign.make_phase2 a` writes `q3b.csv`, `q4-extra.csv` and `reference-q1.csv`;
  3. `python -m campaign.run` on these three plans, and `python -m campaign.run --features campaign/plans/q4.csv campaign/plans/q4-extra.csv`;
  4. `make_references`, then `make_phase2 b` (HiGHS on the additional instances that branch and bound v2 does not solve, Q3-B on the instances of Q1 solved by HiGHS), and its runs;
  5. `make_references`, then `make_phase2 c` (RWLS for $z_{best}$ on the generated instances of Q4 still without an optimum), its runs, and `make_references` a last time.
  Each stage stops if a run of the stages before has no row or if `data/reference.csv` is out of date, and never overwrites a plan.
- `run.py` executes the plans, one run at a time, each in a new process: `python -m campaign.run campaign/plans/reference.csv campaign/plans/q1a.csv` writes to `results/raw/`, and `python -m campaign.run --pilot campaign/plans/pilot/q1a.csv` to `results/pilot/`. The same command resumes after an interruption. A change of machine or of system version stops the campaign, so turn off automatic system updates before starting it.
- `make_pilot.py` writes the plans of the pilot in `campaign/plans/pilot/`: rows of the campaign plans, unchanged, about one hour of computing on the campaign machine. `--check` compares the committed pilot plans with a new build.
- `trial.py` checks that the tools work together before the pilot: `python -m campaign.trial` takes about sixty rows of the plans with short budgets, runs them, writes the reference values, reads everything back with `results.py` and runs the analysis scripts. It needs committed code, writes to `results/scratch/trial/` and prints a summary.

## Workflow

- One branch per issue (`feat/<short-name>`), then a pull request into `main`, reviewed by another member.
- Write `Closes #<issue number>` in the pull request description.
- Fill the "Time spent (h)" field of the issue.
