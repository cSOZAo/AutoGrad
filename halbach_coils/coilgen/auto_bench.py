"""Prepare winding coupons from a selected mold or compare a paired field survey."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import manifold3d as m3d
import numpy as np

from .assembly import _solid, trimesh_from_manifold
from .final_field import field_at_points, load_final_current_path
from .geometry import b0_unit_vector
from .shell import export_validated_shell_stl, load_shell_stl


def coupons(mold, path, locations, output, size_mm=30):
    """Crop printable patches of the actual mold, preserving its groove dimensions."""
    files = mold if isinstance(mold, (list, tuple)) else [mold]
    solids = [_solid(load_shell_stl(f, units="mm"), "source mold") for f in files]
    output.mkdir(parents=True, exist_ok=False)
    # Choose the lead station nearest the shell rim, where the cable exits its groove.
    height = max(abs(s.bounding_box()[i]) for s in solids for i in (2, 5))
    exit_z = np.copysign(height, path[0, 2])
    exit_index = np.argmin(np.abs(1000 * path[:, 2] - exit_z))
    centers = {
        "lead-exit": path[exit_index],
        "turns": locations.get("turn_xyz_m", locations.get("wire_xyz_m")),
        "crossover": locations.get("crossover_xyz_m"),
    }
    exported = []
    for name, center in centers.items():
        if center is None:
            continue
        cube = m3d.Manifold.cube([size_mm] * 3, center=True).translate(np.asarray(center) * 1000)
        before = len(exported)
        for i, solid in enumerate(solids):
            patch = solid ^ cube
            if patch.is_empty():
                continue
            suffix = f"-half-{i + 1}" if len(solids) > 1 else ""
            destination = output / (name + suffix + ".stl")
            export_validated_shell_stl(trimesh_from_manifold(patch), destination)
            exported.append(str(destination))
        if len(exported) == before:
            raise ValueError(f"Coupon region {name} misses the selected mold.")
    return exported


def compare(path, axis, b0, csv_path, current, roi_axis_m=None):
    if not np.isfinite(current) or current <= 0:
        raise ValueError("The measurement current magnitude must be positive.")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = np.array(
        [[float(r[k]) for k in ("x_mm", "y_mm", "z_mm", "b_plus_mT", "b_minus_mT")] for r in rows]
    )
    if len(rows) < 2 or not np.isfinite(values).all():
        raise ValueError("Provide at least two finite paired measurements.")
    xyz = values[:, :3].T / 1000
    u = xyz["xyz".index(axis)]
    if np.ptp(u) == 0:
        raise ValueError("Survey must span the gradient axis.")
    measured = (values[:, 3] - values[:, 4]) / (2 * current)
    model = b0_unit_vector(b0) @ field_at_points(path, xyz) * 1000
    difference = measured - model
    worst = np.argmax(np.abs(difference))

    def fit(values):
        slope, offset = np.polyfit(u, values, 1)
        residual = values - (offset + slope * u)
        variance = np.sum((values - np.mean(values)) ** 2)
        amplitude = abs(slope) * roi_axis_m if roi_axis_m else 0
        return dict(
            slope=float(slope),
            sample_r2=float(1 - np.sum(residual**2) / variance) if variance else None,
            peak_error_pct=float(100 * max(abs(residual)) / amplitude) if amplitude else None,
        )

    observed, predicted = fit(measured), fit(model)
    return dict(
        points=len(rows),
        current_A=current,
        measured_slope_mT_per_m_per_A=observed["slope"],
        simulated_slope_mT_per_m_per_A=predicted["slope"],
        measured_sample_r2=observed["sample_r2"],
        simulated_sample_r2=predicted["sample_r2"],
        measured_peak_error_pct=observed["peak_error_pct"],
        simulated_peak_error_pct=predicted["peak_error_pct"],
        rms_difference_mT_per_A=float(np.sqrt(np.mean(difference**2))),
        peak_difference_mT_per_A=float(abs(difference[worst])),
        worst_xyz_mm=values[worst, :3].tolist(),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Completed auto_design.json")
    parser.add_argument("axis", choices=list("xyz"))
    sub = parser.add_subparsers(dest="action", required=True)
    coupon = sub.add_parser("coupons")
    coupon.add_argument("output", type=Path)
    survey = sub.add_parser("survey")
    survey.add_argument("csv", type=Path)
    survey.add_argument("--current-a", required=True, type=float)
    args = parser.parse_args(argv)
    doc = json.loads(args.study.read_text(encoding="utf8"))
    if doc["status"] != "complete" or args.axis not in doc["selected"]:
        parser.error("The study must contain a selected design for this axis.")
    row = next(r for r in doc["axes"][args.axis] if r["directory"] == doc["selected"][args.axis])

    # The conductor is verified against its STL even if the measurement runs on another machine.
    stored_path = PureWindowsPath if PureWindowsPath(row["directory"]).drive else PurePosixPath

    def artifact(value):
        relative = stored_path(value).relative_to(stored_path(row["directory"]).parent.parent)
        return args.study.parent.joinpath(*relative.parts)

    path, axis, b0 = load_final_current_path(artifact(row["final"]))
    if args.action == "coupons":
        molds = [artifact(f) for f in row["molds"]]
        sources = row["cad_validation"]["sources"]
        for mold in molds:
            expected = sources.get("former_sha256") or sources["former_sha256_by_name"][mold.name]
            with mold.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    parser.error("Selected mold STL hash mismatch.")
        result = coupons(molds, path, row["manufacturing"], args.output)
    else:
        if row["positive_gradient_current"] == "path end to start":
            path = path[::-1]
        layer = next(layer for layer in doc["request"]["layers"] if layer["axis"] == axis)
        radius = layer["roi_mm"]["xyz".index(axis)] / 1000
        result = compare(path, axis, b0, args.csv, args.current_a, radius)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
