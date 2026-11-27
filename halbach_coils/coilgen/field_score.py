"""Score the sampled linearity of a saved terminal-to-terminal conductor at 1 A."""

import argparse
import json

import numpy as np

from .final_field import field_at_points, load_final_current_path
from .geometry import b0_unit_vector


def _grid(n, count):
    """Cell centers inside the unit ball, Fibonacci surface points and axis tips."""
    centers = (np.arange(n) + 0.5) * (2 / n) - 1
    cube = np.array(np.meshgrid(centers, centers, centers, indexing='ij')).reshape(3, -1)
    interior = cube[:, np.sum(cube**2, axis=0) < 1]
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    angle = np.pi * (3 - np.sqrt(5)) * k
    r = np.sqrt(1 - z*z)
    boundary = np.vstack((r*np.cos(angle), r*np.sin(angle), z))
    return np.column_stack((interior, boundary, np.eye(3), -np.eye(3))), interior.shape[1]


def _score(coords, field, n_volume, axis, radius):
    u = coords[axis]
    volume = field[:n_volume]
    centered_u = u[:n_volume] - u[:n_volume].mean()
    centered_b = volume - volume.mean()
    slope = float((centered_u @ centered_b) / (centered_u @ centered_u))
    amplitude = abs(slope) * radius
    variance = centered_b @ centered_b
    if variance == 0 or amplitude <= 64 * np.finfo(float).eps * np.max(np.abs(field)):
        raise ValueError('The sampled field has no resolvable gradient along the selected axis.')
    offset = float(volume.mean() - slope * u[:n_volume].mean())
    residual = field - offset - slope*u
    worst = int(np.argmax(np.abs(residual)))
    score = dict(slope_mT_per_m_per_A=slope, offset_mT_per_A=offset,
                 volume_r2=float(1 - residual[:n_volume] @ residual[:n_volume] / variance),
                 peak_error_pct=float(100 * abs(residual[worst]) / amplitude),
                 worst_xyz_m=coords[:, worst].tolist())
    if not all(np.all(np.isfinite(value)) for value in score.values()):
        raise ValueError('The sampled field fit is nonfinite.')
    return score


def score_conductor(path, axis, b0, roi_m, *, max_error_pct=None, min_r2=None):
    """Return a single-grid survey or a threshold decision checked on finer grids."""
    if axis not in ('x', 'y', 'z'):
        raise ValueError('Expected physical gradient axis x, y or z.')
    direction = b0_unit_vector(b0)
    radii = np.asarray(roi_m, dtype=float)
    if radii.shape != (3,) or not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError('ROI semi-axes must be three finite positive lengths in metres.')
    if max_error_pct is not None and min_r2 is not None:
        raise ValueError('Select one field tolerance.')
    if max_error_pct is not None and (not np.isfinite(max_error_pct) or max_error_pct < 0):
        raise ValueError('Maximum error must be finite and nonnegative.')
    if min_r2 is not None and not 0 <= min_r2 <= 1:
        raise ValueError('Minimum R² must be between zero and one.')

    axis_index = 'xyz'.index(axis)
    passes = []
    previous_coords = np.empty((3, 0))
    previous_field = np.empty(0)
    status = 'unresolved'
    for n, count in ((17, 768), (23, 1536), (29, 3072)):
        unit_grid, n_volume = _grid(n, count)
        if passes:
            hotspot = np.asarray(passes[-1]['worst_xyz_m']) / radii
            neighbors = hotspot[:, None] + np.column_stack((np.eye(3), -np.eye(3))) / n
            neighbors /= np.maximum(1, np.linalg.norm(neighbors, axis=0))
            unit_grid = np.column_stack((unit_grid, neighbors))
        coords = radii[:, None] * unit_grid
        field = (direction @ field_at_points(path, coords)) * 1000
        # Fit on the current uniform interior. Retain every earlier sample for peak error.
        coords = np.column_stack((coords, previous_coords))
        field = np.concatenate((field, previous_field))
        score = _score(coords, field, n_volume, axis_index, radii[axis_index])
        passes.append(dict(score, cells_per_axis=n, fibonacci_points=count,
                           volume_samples=n_volume, peak_samples=field.size))
        if min_r2 is None and max_error_pct is None:
            status = 'sampled'
            break
        passed = (score['peak_error_pct'] <= max_error_pct if min_r2 is None
                  else score['volume_r2'] >= min_r2)
        passes[-1]['meets_threshold'] = passed
        if len(passes) >= 2 and passes[-2]['meets_threshold'] == passed:
            status = 'passed' if passed else 'failed'
            break
        previous_coords, previous_field = coords, field
    return dict(status=status, gradient_axis=axis, b0_direction=b0, roi_semi_axes_m=radii.tolist(),
                max_error_pct=max_error_pct, min_r2=min_r2, passes=passes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('conductor_stl', help='Final STL with its sibling current_path.npz')
    parser.add_argument('--roi-mm', nargs=3, type=float, required=True, metavar=('RX', 'RY', 'RZ'))
    tolerance = parser.add_mutually_exclusive_group()
    tolerance.add_argument('--max-error-pct', type=float)
    tolerance.add_argument('--min-r2', type=float)
    args = parser.parse_args(argv)
    try:
        path, axis, b0 = load_final_current_path(args.conductor_stl)
        report = score_conductor(path, axis, b0, np.asarray(args.roi_mm)/1000,
                                 max_error_pct=args.max_error_pct, min_r2=args.min_r2)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report['status'] in ('failed', 'unresolved') else 0


if __name__ == '__main__':
    raise SystemExit(main())
