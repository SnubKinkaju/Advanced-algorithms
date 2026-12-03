"""Camera placement instances in the style of Kritter et al. (2021), reduced to the floor plane.

A hall of width x height metres contains rectangular exhibit stands. The points to monitor lie
on a regular grid of the free floor. Cameras can be mounted on the walls and on a ceiling grid,
each with several horizontal orientations. A camera covers a point when three tests pass, as in
Kritter et al. (2021, Sec. 3.4):
- range: the 3D range is r = R_h / (2 P tan(F_h / 2)), from the horizontal resolution R_h, the
  horizontal field of view F_h and the pixel density P required by IEC 62676-4. On the floor
  plan, the height difference between the camera and the target is removed;
- field of view: the direction of the point is within F_h / 2 of the camera axis;
- occlusion: the segment from the camera to the point crosses no stand.

Empty candidates, duplicates and candidates contained in another one are removed (the
domination check of Beasley, recalled by Kritter et al. 2021, Sec. 2.3; Brevilliers et al. 2018). This does not change the optimum: a contained candidate can always be
replaced by the one that contains it.

Run `python -m setcover.camera` to write the instances of SPECS to data/instances/camera.
"""

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from setcover.instance import Instance, make_instance
from setcover.io import write_orlib

DIGITS = 3        # coordinates are rounded before any test, so the files give back the same instance
CLEARANCE = 0.25  # no point closer than this to a stand, so that no sight line grazes a corner


@dataclass(frozen=True)
class Spec:
    name: str
    width: float          # metres
    height: float
    stands: int           # number of exhibit stands
    point_step: float     # spacing of the points to monitor
    wall_step: float      # spacing of the mounts along the walls
    ceiling_step: float   # spacing of the ceiling mounts
    seed: int             # places the stands
    resolution: int = 1920          # horizontal pixels, as in Kritter et al. (2021, Sec. 4.1)
    fov_deg: float = 65.0           # horizontal field of view, as in Kritter et al. (2021, Sec. 4.1)
    # Kritter et al. use 25 px/m ("detection"), which gives a 60 m range: in our halls every camera
    # would see almost everything. We use the "recognition" level of IEC 62676-4 (12 m range).
    pixel_density: float = 125.0   # px/m
    camera_height: float = 2.5      # metres, our choice (a low ceiling)
    target_height: float = 1.5      # metres, height of a face
    orientations: int = 8           # pan step pi/4, one of the steps of Kritter et al. (2021, Table 4)


SPECS = (
    Spec("camera_fov_small", 24, 16, stands=6, point_step=1.6, wall_step=2.0, ceiling_step=2.0, seed=7),
    Spec("camera_fov_medium", 32, 20, stands=10, point_step=1.2, wall_step=1.5, ceiling_step=2.0, seed=11),
    Spec("camera_fov_large", 40, 24, stands=14, point_step=1.0, wall_step=1.0, ceiling_step=2.0, seed=13),
)


def camera_range(spec: Spec) -> float:
    """Distance at which the camera still gives spec.pixel_density pixels per metre."""
    return spec.resolution / (2 * spec.pixel_density * math.tan(math.radians(spec.fov_deg) / 2))


def floor_range(spec: Spec) -> float:
    """Range measured on the floor plan, once the camera-target height difference is removed."""
    r, dh = camera_range(spec), spec.camera_height - spec.target_height
    return math.sqrt(r * r - dh * dh)


def crosses(p, q, box) -> bool:
    """True if the segment pq goes through the inside of box = (x0, y0, x1, y1) (Liang-Barsky)."""
    x0, y0, x1, y1 = box
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for a, b in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if a == 0:
            if b <= 0:
                return False
        else:
            t = b / a
            if a < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 >= t1:
                return False
    return t1 - t0 > 1e-9


def place_stands(spec: Spec) -> list[tuple[float, float, float, float]]:
    """Random stands, at least 1.5 m from the walls and 1 m from each other."""
    rng = np.random.default_rng(spec.seed)
    stands = []
    for _ in range(10_000):
        if len(stands) == spec.stands:
            return stands
        w, h = rng.uniform(1.5, 3.0), rng.uniform(0.6, 1.2)
        if rng.random() < 0.5:
            w, h = h, w
        x, y = rng.uniform(1.5, spec.width - 1.5 - w), rng.uniform(1.5, spec.height - 1.5 - h)
        box = tuple(round(v, DIGITS) for v in (x, y, x + w, y + h))
        if all(box[2] + 1 < b[0] or b[2] + 1 < box[0] or box[3] + 1 < b[1] or b[3] + 1 < box[1] for b in stands):
            stands.append(box)
    raise ValueError(f"{spec.name}: cannot place {spec.stands} stands in the hall")


def _near_stand(x, y, stands, margin) -> bool:
    return any(b[0] - margin <= x <= b[2] + margin and b[1] - margin <= y <= b[3] + margin for b in stands)


def _grid(length: float, step: float) -> list[float]:
    return [round(v, DIGITS) for v in np.arange(step / 2, length, step)]


def floor_points(spec: Spec, stands) -> list[tuple[float, float]]:
    return [(x, y) for x in _grid(spec.width, spec.point_step) for y in _grid(spec.height, spec.point_step)
            if not _near_stand(x, y, stands, CLEARANCE)]


def mounts(spec: Spec, stands) -> list[tuple[float, float]]:
    """Mounts along the four walls, then on a ceiling grid away from the stands."""
    out = []
    for x in _grid(spec.width, spec.wall_step):
        out += [(x, 0.05), (x, round(spec.height - 0.05, DIGITS))]
    for y in _grid(spec.height, spec.wall_step):
        out += [(0.05, y), (round(spec.width - 0.05, DIGITS), y)]
    out += [(x, y) for x in _grid(spec.width, spec.ceiling_step) for y in _grid(spec.height, spec.ceiling_step)
            if not _near_stand(x, y, stands, CLEARANCE)]
    return out


def candidates(spec: Spec, points, positions, stands) -> list[tuple[tuple[float, float], float, list[int]]]:
    """(mount, axis in degrees, covered points) for every mount and orientation, before reduction."""
    reach, half = floor_range(spec), math.radians(spec.fov_deg) / 2
    out = []
    for c in positions:
        visible = [i for i, p in enumerate(points)
                   if math.dist(p, c) <= reach and not any(crosses(c, p, b) for b in stands)]
        for k in range(spec.orientations):
            axis = 2 * math.pi * k / spec.orientations
            seen = [i for i in visible
                    if abs((math.atan2(points[i][1] - c[1], points[i][0] - c[0]) - axis + math.pi)
                           % (2 * math.pi) - math.pi) <= half]
            out.append((c, round(math.degrees(axis), DIGITS), seen))
    return out


def reduce(raw):
    """Keep one copy of each candidate that is not empty and not contained in another one."""
    masks = {}
    for c, angle, seen in raw:
        mask = sum(1 << i for i in seen)
        if mask and mask not in masks:
            masks[mask] = (c, angle, seen)
    kept = []
    for mask in sorted(masks, key=lambda mk: -mk.bit_count()):
        if not any(mask & other == mask for other, _ in kept):
            kept.append((mask, masks[mask]))
    return [geometry for _, geometry in kept]


def generate(spec: Spec):
    """The instance, the points, the kept candidates (mount, angle) and the stands of spec."""
    stands = place_stands(spec)
    points = floor_points(spec, stands)
    kept = reduce(candidates(spec, points, mounts(spec, stands), stands))
    inst = make_instance(spec.name, len(points), [seen for _, _, seen in kept])
    uncovered = [i for i, c in enumerate(inst.covering) if not c]
    if uncovered:
        raise ValueError(f"{spec.name}: points {uncovered[:5]} are seen by no camera")
    return inst, points, [(c, angle) for c, angle, _ in kept], stands


def write(spec: Spec, folder: str | Path) -> Instance:
    """Write <name>.txt, <name>-layout.csv, <name>-stands.csv and <name>-spec.json in folder."""
    folder = Path(folder)
    inst, points, cameras, stands = generate(spec)
    write_orlib(inst, folder / f"{spec.name}.txt")
    with (folder / f"{spec.name}-layout.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "x_m", "y_m", "angle_deg"])
        writer.writerows([f"P{i + 1}", x, y, ""] for i, (x, y) in enumerate(points))
        writer.writerows([f"C{j + 1}", x, y, angle] for j, ((x, y), angle) in enumerate(cameras))
    with (folder / f"{spec.name}-stands.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["x0_m", "y0_m", "x1_m", "y1_m"])
        writer.writerows(stands)
    derived = {"camera_range_m": round(camera_range(spec), DIGITS), "floor_range_m": round(floor_range(spec), DIGITS),
               "n": inst.n, "m": inst.m}
    (folder / f"{spec.name}-spec.json").write_text(json.dumps({**asdict(spec), **derived}, indent=2) + "\n")
    return inst


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "data" / "instances" / "camera"
    for spec in SPECS:
        inst = write(spec, target)
        print(f"{spec.name}: n = {inst.n}, m = {inst.m}")
