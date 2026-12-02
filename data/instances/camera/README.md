# Camera placement instances

Both cases model a fictional open exhibition hall. A point is a location to monitor. A subset contains the points visible from one candidate ceiling mount. Installing any camera costs one unit. The objective is to cover every point with as few cameras as possible.

We use a simplified top-down footprint. A camera covers a point when their Euclidean floor distance is at most 3 metres, including the boundary. All cameras have the same range and a full circular field of view. The halls have no internal walls or obstacles. Coverage is evaluated at the listed points only.

| Instance | Floor | Monitored points | Candidate mounts | Input and map |
| --- | --- | ---: | ---: | --- |
| Small pilot | 16 × 8 m | 8 | 6 | [Solver input](camera_small.txt) · [Coordinates](camera_small-layout.csv) |
| Large case | 24 × 16 m | 96 | 64 | [Solver input](camera_large.txt) · [Coordinates](camera_large-layout.csv) |

## Small pilot

The two rows of points represent two rows of exhibits. The circles show the footprint of one minimum placement.

![Small hall with eight points, six candidate mounts and the footprints of cameras C1, C4 and C6](camera_small-plan.png)

| Candidate | Points visible |
| --- | --- |
| C1 | P1, P5 |
| C2 | P1, P2 |
| C3 | P5, P6 |
| C4 | P2, P3, P6, P7 |
| C5 | P3, P4 |
| C6 | P4, P8 |

**Pilot check.** C1, C4 and C6 cover all eight points. No candidate sees two of P1, P3 and P8, so any solution needs at least three cameras. This establishes the minimum independently of the solvers.

## Large case

The larger hall has eight rows of exhibits and staggered mounting positions, with small offsets from a regular grid. Each point can be seen from two to seven positions. The CSV records the fixed layout in metres from the lower-left corner and allows the same placement to be redrawn after the official runs.

![Large hall with 96 monitored points and 64 candidate mounts](camera_large-plan.png)

**Local reference check.** The LP relaxation has value 18.375, so an integer placement needs at least 19 cameras. RWLS found a verified cover of size 19, and HiGHS independently returned 19 with optimal status. This gives a target for checking the campaign outputs. The campaign will measure how often and how quickly each method reaches it.

## Campaign handoff

The two TXT files use the repository's unweighted OR-Library format. Each point lists the cameras that cover it. Layout IDs start at P1 and C1. In original file order, solver index 0 is C1, index 1 is C2, and so on. If a run shuffles the subsets, map selected indices back to the original file order before plotting: for a permutation defined by `shuffled[j] = original[perm[j]]`, the mount label of selected index `j` is `C{perm[j] + 1}`. Apply this conversion only once.

Use the filename stems `camera_small` and `camera_large` as instance keys. In the draft manifest, family, group and block are all `camera`. Leave generator probability and seed empty. The solver files are fixed inputs for the pilot and main campaign.

From the repository root, run these local checks:

```sh
make test TEST_PATH=tests/test_camera_instances.py
make run METHOD=highs INSTANCE=data/instances/camera/camera_small.txt TIME_LIMIT=2
make run METHOD=branch_and_bound_v2 INSTANCE=data/instances/camera/camera_small.txt TIME_LIMIT=2
make run METHOD=greedy INSTANCE=data/instances/camera/camera_large.txt TIME_LIMIT=2
make run METHOD=rwls INSTANCE=data/instances/camera/camera_large.txt TIME_LIMIT=2 SEED=0
make run METHOD=highs INSTANCE=data/instances/camera/camera_large.txt TIME_LIMIT=2
```

The two-second limit is for these input checks. Khayr runs the official Q5 batch on the campaign machine with the agreed budgets and seeds. Use those runs for timing and quality comparisons in the report. To redraw the input maps in an environment with Matplotlib 3.7 or later, run `python data/instances/camera/plot_layouts.py`.

## Analyse a batch

From the repository root, install the plotting dependency and process the campaign files:

```sh
python -m pip install -e '.[analysis]'
python -m analysis.cameras --help
```

The default inputs are `results/raw/q5.csv`, `results/raw/q5-solutions.jsonl` and `data/reference.csv`. For shuffled runs, use `--indices original` when the campaign has already mapped the selected cameras back to file order. If the campaign returns positions in shuffled order **and** uses `numpy.random.default_rng(k).permutation(m)`, use `--indices numpy-shuffled`. Check the campaign's permutation convention before choosing. File-order runs need no flag.

The script checks every selected cover against the input instance. It groups repetitions by hall, method and budget. Mean time includes interrupted attempts. Sizes and gaps use verified covers, including covers returned at the time limit. A missing reference leaves its gap empty. The output contains `summary.csv`, the report tables, the best placement per hall as a PDF and the corresponding camera IDs and run IDs in `placements.json`.

For example, to process a pilot that exports original indices, use `python -m analysis.cameras --batch results/pilot --indices original`. A pilot or local preview writes its exports inside its own batch directory. The official batch writes to `results/figures/cameras/`.
