# Camera placement instances

A point is a location to monitor. A subset contains the points that one candidate camera can see. Installing any camera costs one unit. The objective is to cover every point with as few cameras as possible.

There are two kinds of instances. The two hand-made halls use a simple disk model and are kept as a baseline with a known optimum. The three generated halls use the camera model of Kritter et al. (2021): limited range, field of view and occlusion. They are the instances where the methods can be compared.

| Instance | Model | Floor | Points $n$ | Candidates $m$ | Reference check |
| --- | --- | --- | ---: | ---: | --- |
| `camera_small` | disk, 3 m | 16 × 8 m | 8 | 6 | optimum 3 (proof below) |
| `camera_large` | disk, 3 m | 24 × 16 m | 96 | 64 | optimum 19 (LP bound and HiGHS) |
| `camera_fov_small` | field of view | 24 × 16 m | 138 | 428 | optimum 8 (HiGHS) |
| `camera_fov_medium` | field of view | 32 × 20 m | 433 | 991 | optimum 14 (HiGHS, 300 s, campaign) |
| `camera_fov_large` | field of view | 40 × 24 m | 911 | 1722 | between 18 and 20 |

## Hand-made halls (disk model)

Both cases model a fictional open exhibition hall. We use a simplified top-down footprint. A camera covers a point when their Euclidean floor distance is at most 3 metres, including the boundary. All cameras have the same range and a full circular field of view. The halls have no internal walls or obstacles. Coverage is evaluated at the listed points only.

These halls are unit-disk covers. They check that every method reads the files and returns a valid cover with a known optimum. They are too easy to compare the methods: in our local checks, RWLS and simulated annealing reach the optimum of `camera_large` on every seed in less than 0.1 s, and branch and bound v2 proves it in less than 1 s.

### Small hall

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

**Optimum check.** C1, C4 and C6 cover all eight points. No candidate sees two of P1, P3 and P8, so any solution needs at least three cameras. This establishes the minimum independently of the solvers.

### Large hall

The larger hall has eight rows of exhibits and staggered mounting positions, with small offsets from a regular grid. Each point can be seen from two to seven positions. The CSV records the fixed layout in metres from the lower-left corner and allows the same placement to be redrawn after the official runs.

![Large hall with 96 monitored points and 64 candidate mounts](camera_large-plan.png)

**Local reference check.** The LP relaxation has value 18.375, so an integer placement needs at least 19 cameras. RWLS found a verified cover of size 19, and HiGHS independently returned 19 with optimal status.

## Generated halls (field-of-view model)

The halls are written by `src/setcover/camera.py`. A hall contains rectangular exhibit stands placed at random with a fixed seed. The points to monitor lie on a regular grid of the free floor. Cameras can be mounted along the walls and on a ceiling grid, and each mount has 8 horizontal orientations. A camera covers a point when three tests pass, as in Kritter et al. (2021, Sec. 3.4):

- **range:** the floor distance is at most $\sqrt{r^2 - (h_c - h_t)^2}$, with $r = R_h / (2 P \tan(F_h / 2))$;
- **field of view:** the direction of the point is within $F_h / 2$ of the camera axis;
- **occlusion:** the segment from the camera to the point crosses no stand.

| Parameter | Value | Source |
| --- | --- | --- |
| Horizontal resolution $R_h$ | 1920 px | Kritter et al. (2021, Sec. 4.1) |
| Horizontal field of view $F_h$ | 65° | Kritter et al. (2021, Sec. 4.1) |
| Pixel density $P$ | 125 px/m | "Recognition" level of IEC 62676-4 |
| Range $r$ | 12.06 m (12.01 m on the floor) | formula above |
| Camera height $h_c$ | 2.5 m | our choice |
| Target height $h_t$ | 1.5 m | height of a face |
| Orientations per mount | 8 (step $\pi/4$) | one of the steps of Kritter et al. (2021, Table 4) |

Kritter et al. use $P = 25$ px/m, the "detection" level. It gives a range of about 60 m, so in halls of this size every camera would see almost the whole floor. We use the stricter "recognition" level instead.

Before writing, the generator removes empty candidates, duplicates and candidates contained in another one. This is Beasley's domination check, recalled by Kritter et al. (2021, Sec. 2.3) and used by Brévilliers et al. (2018). It does not change the optimum, since a contained candidate can always be replaced by the one that contains it. The test suite checks this on a small hall.

Each generated hall has four files:

- `<name>.txt`: the solver input, in the repository's OR-Library format;
- `<name>-layout.csv`: points `P<i>` and cameras `C<j>` with their coordinates in metres; cameras also have their axis `angle_deg`. Several cameras can share one mount with different axes;
- `<name>-stands.csv`: the stands as rectangles `x0_m, y0_m, x1_m, y1_m`;
- `<name>-spec.json`: every parameter of the hall, the range and the sizes $n$ and $m$.

To write the files again, run `PYTHONPATH=src python -m setcover.camera` from the repository root. The test suite checks that this gives back the committed files byte for byte, and that the coverage recomputed from the layout matches the solver input.

![Generated medium hall with its stands, points and candidate mounts](camera_fov_medium-plan.png)

**Local reference check.** These values come from HiGHS with a 60 s limit and from RWLS and simulated annealing with 10 s and 5 seeds. Every cover was checked.

| Instance | LP bound | Lower bound | Best cover found | HiGHS, 60 s |
| --- | ---: | ---: | ---: | --- |
| `camera_fov_small` | 7.06 | 8 | 8 | 8, optimal |
| `camera_fov_medium` | 12.35 | 13 | 14 | 15, not proved |
| `camera_fov_large` | 17.14 | 18 | 20 | 21, not proved |

In the reference runs of the campaign (300 s), HiGHS proved the optimum 14 of `camera_fov_medium` in about 10 s. On `camera_fov_large` it found 20 without a proof, with a lower bound of 18, so the reference value of this hall is the best known value 20. These values are in `data/reference.csv`.

**References.**
J. Kritter, M. Brévilliers, J. Lepagnot, L. Idoumghar. On the computational cost of the set cover approach for the optimal camera placement problem and possible set-cover-inspired trade-offs for surveillance infrastructure design. *RAIRO Operations Research*, 55(4):2069-2091, 2021.
M. Brévilliers, J. Lepagnot, L. Idoumghar, M. Rebai, J. Kritter. Hybrid differential evolution algorithms for the optimal camera placement problem. *Journal of Systems and Information Technology*, 20:446-467, 2018.
IEC 62676-4:2014. Video surveillance systems for use in security applications, Part 4: Application guidelines.

## Campaign handoff

The TXT files use the repository's unweighted OR-Library format. Each point lists the cameras that cover it. Layout IDs start at P1 and C1 in every hall. In file order, solver index 0 is C1, index 1 is C2, and so on. The campaign script writes the selected cameras of every run in file order, shuffled runs included (data contract, section 2), so index `j` of a solution line is always camera `C{j + 1}`.

Use the filename stems of the five halls as instance keys. In the manifest, family, group and block are all `camera`. Leave the generator probability and the seed empty for all five halls, as the data contract does for every instance outside the family `generated`. The seed of a generated hall stays in its `<name>-spec.json`. The solver files are fixed inputs for the pilot and main campaign.

From the repository root, run these local checks:

```sh
make test TEST_PATH=tests/test_camera_instances.py
make test TEST_PATH=tests/test_camera_generator.py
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
python analysis/cameras.py --batch results/raw --references data/reference.csv
```

These are also the default inputs. The script reads the files with `setcover.results`, so it applies the rules of the data contract (section 7) like every other analysis script:

- every cover is checked against the file of its hall, taken from `data/instances/manifest.csv`;
- the file order (shuffle 0) and the shuffles give two separate rows, never one mean;
- the cover of a heuristic with an overrun (`time > time_limit + 1`) is left out of the sizes, the gaps, the mean time and the best placement;
- the number of cameras is given as median, minimum and maximum over the usable covers, with the gaps $g$ and $g_{LB}$ of the mean, the runs that reach the reference value and their mean time to reach it, and the proofs of the exact methods.

The output contains `summary.csv`, the report tables (`q5-tables.tex`), the best placement per hall as a PDF and the corresponding camera IDs and run IDs in `placements.json`. The official batch writes to `results/figures/cameras/`; any other batch, such as `results/pilot` or the trial, writes inside its own folder.