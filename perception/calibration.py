"""Fit a pixel-to-base planar homography and report held-out errors in mm."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (640, 480)
ERROR_FIELDS = ("point_id", "x_true_m", "y_true_m", "x_est_m", "y_est_m", "error_mm")


def project_path(value):
    return ROOT / Path(value).expanduser()


def pixel_to_base(matrix, pixels):
    pixels = np.asarray(pixels, dtype=float)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("Expected finite pixel pairs")
    mapped = pixels @ matrix[:, :2].T + matrix[:, 2]
    if not np.isfinite(mapped).all() or np.any(np.abs(mapped[:, 2]) < 1e-10):
        raise ValueError("Point outside finite calibration plane")
    return mapped[:, :2] / mapped[:, 2, None]


def checked_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Invalid homography")
    corners = np.array([(0, 0), (639, 0), (639, 479), (0, 479)])
    denominator = corners @ matrix[2, :2] + matrix[2, 2]
    if denominator.min() <= 0 <= denominator.max():
        raise ValueError("Projective horizon crosses the camera image")
    return matrix


def load_calibration(path):
    with project_path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or data.get("calibrated") is not True:
        raise ValueError("Fit measured calibration points before starting vision")
    if (data.get("version") != 1 or data.get("frame_id") != "base_link"
            or data.get("image_size") != list(IMAGE_SIZE) or data.get("plane") != "cube_top"
            or data.get("method") != "homography_px_to_m"):
        raise ValueError("Expected 640x480 cube-top calibration in base_link metres")
    return checked_matrix(data["pixel_to_base_transform"])


def fit_points(rows):
    splits = {"fit": [], "validation": []}
    ids, pixels, positions = set(), set(), set()
    for row in rows:
        name, split = row["point_id"].strip(), row["split"].strip()
        uv = tuple(float(row[key]) for key in ("u_px", "v_px"))
        xy = tuple(float(row[key]) for key in ("x_base_m", "y_base_m"))
        if (not name or name in ids or uv in pixels or xy in positions or split not in splits
                or not np.isfinite(uv + xy).all()
                or not (0 <= uv[0] < IMAGE_SIZE[0] and 0 <= uv[1] < IMAGE_SIZE[1])):
            raise ValueError(f"Invalid or repeated calibration point: {name!r}")
        ids.add(name)
        pixels.add(uv)
        positions.add(xy)
        splits[split].append((name, uv, xy))
    if len(splits["fit"]) < 4 or not splits["validation"]:
        raise ValueError("Supply at least four fit points and one independent validation point")
    _, source, dest = zip(*splits["fit"])
    # Four points with three collinear pairs can yield a spurious full-rank
    # matrix from a numerical solver. Check the independent constraints first.
    a = np.column_stack((source, np.ones(len(source))))
    zero = np.zeros_like(a)
    x, y = np.asarray(dest).T
    design = np.vstack((np.column_stack((a, zero, -x[:, None] * a)),
                        np.column_stack((zero, a, -y[:, None] * a))))
    if np.linalg.matrix_rank(design) < 8:
        raise ValueError("Fit points do not determine a unique homography")
    matrix, _ = cv2.findHomography(np.asarray(source), np.asarray(dest), method=0)
    matrix = checked_matrix(matrix)
    errors = []
    for name, uv, xy in splits["validation"]:
        estimate = pixel_to_base(matrix, [uv])[0]
        error_mm = np.linalg.norm(estimate - xy) * 1000
        errors.append(dict(zip(ERROR_FIELDS, (name, *xy, *estimate, float(error_mm)))))
    return matrix, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", required=True)
    parser.add_argument("--output", default="calibration.yaml")
    parser.add_argument("--errors", default="records/calibration_errors.csv")
    args = parser.parse_args()
    points, output, report = (project_path(p).resolve() for p in (args.points, args.output, args.errors))
    if len({points, output, report}) != 3:
        parser.error("Use distinct paths for points, YAML and errors")
    with points.open(encoding="utf-8-sig", newline="") as stream:
        matrix, errors = fit_points(csv.DictReader(stream))
    distances = [row["error_mm"] for row in errors]
    stats = {"mean": float(np.mean(distances)), "max": float(max(distances)), "count": len(errors)}
    calibration = {"calibrated": True, "version": 1, "frame_id": "base_link",
                   "image_size": list(IMAGE_SIZE), "plane": "cube_top", "method": "homography_px_to_m",
                   "pixel_to_base_transform": matrix.tolist(), "validation_error_mm": stats,
                   "validation_records": args.errors}
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows(errors)
    output.write_text(yaml.safe_dump(calibration, sort_keys=False), encoding="utf-8")
    print(f"Held-out points: {len(errors)}, mean {stats['mean']:.2f} mm, max {stats['max']:.2f} mm")


if __name__ == "__main__":
    main()
