# Minimum Set Cover

Advanced Algorithms project, Master DSC/MLDM, Université Jean Monnet.

Exact and approximate algorithms for the unweighted minimum set cover problem, compared on generated and benchmark instances.

## Installation

Python 3.10 or later is required. On macOS, the default `python3` may be 3.9: install a recent version with `brew install python@3.12` and use `python3.12` below.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,analysis]"
pytest
```

The extra `analysis` installs Matplotlib and scikit-learn, needed by the scripts in `analysis/`.

## Interactive demo

Run `make ui` from the repository root and open [127.0.0.1:5001](http://127.0.0.1:5001).
The first launch installs Flask. Use `make ui PORT=5050` if port 5001 is busy.
Without Make, install `pip install -e ".[ui]"` in the active environment and run
`python -m flask --app interface.app run --port 5001`. Stop the server with Ctrl+C.

- Choose one of five camera instances and any of the ten methods in the demo.
  Try **Greedy** on `camera_fov_small` for the effect of stands, or **Brute force** on
  `camera_small` to see every combination up to the first minimum cover.
- Use **Next**, **Previous**, the arrow keys, the slider or **Play**. All active fields
  of view remain visible. Orange marks added fields and newly covered points.
  Pink rings mark lost points. **Highlight** shows every point seen by one camera.
- Local runs use seed 1000 and a two-second limit. Long searches show early decisions,
  selected checkpoints and improvements. The counters use the actual camera sets.
  If a DP size guard prevents a run, the demo switches to the eight-point hall with a notice.
- **See result** distinguishes a verified cover from a proof of optimality. The Q5 table
  uses separate archived runs. Select a row to check its cover camera by camera.
  Archived runs only show coverage verification. Use **Run locally** to see search steps.
  The demo never writes experimental results.

Run the interface tests with `make test TEST_PATH=tests/test_interface.py` after installing the UI.

## Structure

- `interface/`: local Flask app, SVG views and playback controls
- `src/setcover/`: code (instances, file readers, generator, bounds, methods)
- `tests/`: automated tests
- `data/benchmarks/`: benchmark instances, origin in `SOURCE.md`
- `doc/`: planning and other documents

To add a method, see `CONTRIBUTING.md`.
