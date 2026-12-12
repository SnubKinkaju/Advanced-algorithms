"""Read the floor plans and trace the visible area for the SVG preview."""

import csv
import math
from functools import lru_cache
from pathlib import Path

from setcover.camera import SPECS, floor_range

DIRECTORY = Path(__file__).resolve().parents[1] / "data/instances/camera"
SPECS_BY_NAME = {s.name: s for s in SPECS}
OPEN_HALLS = {"camera_small": (16, 8), "camera_large": (24, 16)}


@lru_cache(maxsize=5)
def read_hall(name):
    """Keep the original coordinates in metres, with the origin at the lower left."""
    points, cameras, stands = {}, {}, []
    with (DIRECTORY / f"{name}-layout.csv").open() as stream:
        for row in csv.DictReader(stream):
            index = int(row["id"][1:]) - 1
            x, y = float(row["x_m"]), float(row["y_m"])
            if row["id"].startswith("P"):
                points[index] = (x, y)
            else:
                cameras[index] = (x, y, float(row.get("angle_deg") or 0))

    if name in OPEN_HALLS:
        width, height = OPEN_HALLS[name]
        radius, fov = 3, 360
    else:
        spec = SPECS_BY_NAME[name]
        width, height = spec.width, spec.height
        radius, fov = floor_range(spec), spec.fov_deg
        with (DIRECTORY / f"{name}-stands.csv").open() as stream:
            for row in csv.DictReader(stream):
                stands.append(tuple(float(row[key]) for key in ("x0_m", "y0_m", "x1_m", "y1_m")))

    plan = dict(width=width, height=height, stands=stands,
                points=[points[i] for i in range(len(points))])
    return plan, cameras, radius, fov


def ray_length(x, y, dx, dy, radius, stands):
    """Stop the ray at the nearest face of a stand, up to the camera range."""
    distance = radius
    for x0, y0, x1, y1 in stands:
        if dx:
            t = ((x0 if dx > 0 else x1) - x) / dx
            if 0 < t < distance and y0 <= y + t * dy <= y1:
                distance = t
        if dy:
            t = ((y0 if dy > 0 else y1) - y) / dy
            if 0 < t < distance and x0 <= x + t * dx <= x1:
                distance = t
    return distance


def footprint(camera, radius, fov, stands):
    """Sample the outer arc and both sides of each corner where visibility changes.

    The SVG viewport clips the floor boundary. Only the instance determines coverage.
    """
    x, y, direction = camera
    start = math.radians(direction - fov / 2)
    span = math.radians(fov)
    steps = math.ceil(fov)
    angles = {span * i / steps for i in range(steps + 1)}
    for x0, y0, x1, y1 in stands:
        for cx in (x0, x1):
            for cy in (y0, y1):
                angle = (math.atan2(cy - y, cx - x) - start) % math.tau
                for offset in (-1e-7, 1e-7):
                    if 0 < angle + offset < span:
                        angles.add(angle + offset)

    vertices = [(x, y)]
    for angle in sorted(angles):
        dx, dy = math.cos(start + angle), math.sin(start + angle)
        length = ray_length(x, y, dx, dy, radius, stands)
        vertices.append((round(x + length * dx, 4), round(y + length * dy, 4)))
    return vertices
