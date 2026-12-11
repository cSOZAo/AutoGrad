"""Dimensional checks for the terminal-to-terminal winding and its ordered grooves."""

from dataclasses import dataclass

import numpy as np

from pyCoilGen.helpers.wire_geometry import wire_contact_pairs, segment_closest


@dataclass(frozen=True)
class BuildProfile:
    turn_gap_mm: float = 0.10
    crossover_gap_mm: float = 0.0
    groove_wall_mm: float = 0.20
    bend_radius_mm: float = 3.0

    def validate(self):
        if any(not np.isfinite(v) or v < 0 for v in vars(self).values()) or self.bend_radius_mm <= 0:
            raise ValueError("Build allowances must be finite and nonnegative with a positive bend radius.")


def _bend(path, diameter):
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    # Measure over one wire diameter on either side. Include the original vertices
    # as well as uniform stations so a kink between adjacent stations is sampled.
    span = min(diameter, distance[-1] / 3)
    if span <= 0:
        raise ValueError("Zero-length conductor")
    stations = np.unique(
        np.r_[np.arange(span, distance[-1] - span, span / 2), np.clip(distance, span, distance[-1] - span)]
    )

    def at(s):
        return np.column_stack([np.interp(s, distance, coord) for coord in path.T])

    a, b, c = at(stations - span), at(stations), at(stations + span)
    u, v = b - a, c - b
    area2 = np.linalg.norm(np.cross(u, v), axis=1)
    product = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(c - a, axis=1)
    radius = np.divide(product, 2 * area2, out=np.full_like(product, np.inf), where=area2 > 1e-16 * span**2)
    radius[(area2 <= 1e-16 * span**2) & (np.sum(u * v, axis=1) < 0)] = 0
    worst = int(radius.argmin())
    return (float(radius[worst]) * 1000 if np.isfinite(radius[worst]) else None), b[worst].tolist()


def winding_screen(path, cfg):
    from pyCoilGen.helpers.wire_geometry import closed_wire_path

    closed = closed_wire_path(path)
    diameter = cfg.wire.conductor_width
    limit = 2.5 * diameter
    i, j, dist, _ = wire_contact_pairs(closed, limit, closed=True, local_diameter=diameter)
    same = _same_layer(closed, i, j, cfg)
    gap = float(min(dist[same], default=limit) - diameter) * 1000
    # Duplicate the winding once to include the closing bend at the seam.
    radius, _ = _bend(np.concatenate((closed, closed[1:])), diameter)
    return dict(coil_turn_gap_mm=gap, coil_bend_radius_mm=radius)


def _same_layer(coords, i, j, cfg):
    axis = cfg.rotated_cylinder_axis
    radial = np.linalg.norm(coords - np.outer(coords @ axis, axis), axis=1)
    outer = cfg.cylinder_design_radius
    inner = outer + cfg.normal_shift_length
    tolerance = 0.25 * abs(outer - inner)

    def on(layer):
        return np.maximum(abs(radial[:-1] - layer), abs(radial[1:] - layer)) < tolerance

    high, low = on(outer), on(inner)
    return ~((high[i] & low[j]) | (low[i] & high[j]))


def manufacturing_report(cfg, profile, path, rings, *, advisory_web=False):
    """Return lower bounds in mm, limiting positions in physical metres."""
    profile.validate()
    diameter = cfg.wire.conductor_width
    if rings.ndim != 3 or rings.shape[2] != 3 or len(rings) < 3 or not np.isfinite(rings).all():
        raise ValueError("Ordered final groove sections are required.")
    radius, bend_xyz = _bend(path, diameter)
    problems = []
    terminal_extension = (
        np.abs(path[[0, -1]] @ cfg.rotated_cylinder_axis) - cfg.cylinder.height / 2
    ) * 1000
    if np.min(terminal_extension) < -1e-6:
        problems.append("A terminal fails to reach an accessible cylinder end.")
    if radius is not None and radius < profile.bend_radius_mm:
        problems.append(f"Bend radius {radius:.3f} mm requires {profile.bend_radius_mm:g} mm.")
    limit = 2.5 * diameter + max(profile.turn_gap_mm, profile.crossover_gap_mm) / 1000
    i, j, dist, _ = wire_contact_pairs(path, limit, closed=False, local_diameter=diameter)
    same = _same_layer(path, i, j, cfg)
    gap = (dist - diameter) * 1000
    required = np.where(same, profile.turn_gap_mm, profile.crossover_gap_mm)
    if len(gap) and np.min(gap - required) < -1e-8:
        k = int(np.argmin(gap - required))
        problems.append(f"Wire gap {gap[k]:.3f} mm requires {required[k]:g} mm at segments {i[k]}/{j[k]}.")
    same_gap = float(min(gap[same], default=(limit - diameter) * 1000))

    def closest_xyz(mask):
        subset = np.flatnonzero(mask)
        if not len(subset):
            return None
        nearest = subset[np.argmin(dist[subset])]
        a, b = i[[nearest]], j[[nearest]]
        _, _, t, _ = segment_closest(path[a], path[a + 1], path[b], path[b + 1], return_parameters=True)
        return (path[a] + t[:, None] * (path[a + 1] - path[a]))[0].tolist()

    turn_xyz, crossover_xyz = closest_xyz(same), closest_xyz(~same)
    wire_xyz = closest_xyz(np.ones(len(i), dtype=bool))

    # Every side triangle lies inside the convex hull of its two end rings.
    # Separation of these hulls on a tested axis bounds the actual plastic web.
    centers = rings.mean(axis=1)
    reach = np.max(np.linalg.norm(rings - centers[:, None], axis=2))
    shell = cfg.shell
    expansion = max(
        shell.groove_expansion,
        shell.lead_groove_expansion if shell.leads_second_subtract else 0,
        shell.coil_second_expansion if shell.coil_second_subtract else 0,
    )
    bound = 2 * (reach + expansion) + profile.groove_wall_mm / 1000 + diameter * 0.1
    i, j, _, _ = wire_contact_pairs(centers, bound, local_diameter=diameter, closed=False)
    same = _same_layer(centers, i, j, cfg)
    i, j = i[same], j[same]
    web = (bound - 2 * (reach + expansion)) * 1000
    web_xyz = None
    for start in range(0, len(i), 1024):
        a, b = i[start : start + 1024], j[start : start + 1024]
        dist, vec = segment_closest(centers[a], centers[a + 1], centers[b], centers[b + 1])
        direction = vec / np.maximum(dist[:, None], 1e-30)

        def support(ids, other, sign):
            points = rings[ids] - centers[other, None]
            return np.max((points * direction[:, None] * sign).sum(axis=2), axis=1)

        extent_a = np.maximum(support(a, a, 1), support(a + 1, a + 1, 1))
        extent_b = np.maximum(support(b, b, -1), support(b + 1, b + 1, -1))
        gaps = (dist - extent_a - extent_b - 2 * expansion) * 1000
        k = int(np.argmin(gaps))
        if gaps[k] < web:
            web, web_xyz = float(gaps[k]), centers[a[k]].tolist()
    advisories = []
    if web < profile.groove_wall_mm - 1e-8:
        (advisories if advisory_web else problems).append(f"Groove wall lower bound {web:.3f} mm requires {profile.groove_wall_mm:g} mm.")
    floor = (limit - diameter) * 1000
    violations = [0.0, 0.0 if advisory_web else profile.groove_wall_mm - web, -min(terminal_extension)]
    if radius is not None:
        violations.append(profile.bend_radius_mm - radius)
    if len(gap):
        violations.append(float(max(required - gap)))
    return dict(
        passed=not problems,
        problems=problems,
        advisories=advisories,
        bend_radius_mm=radius,
        max_shortfall_mm=float(max(violations)),
        terminal_extension_mm=terminal_extension.tolist(),
        bend_xyz_m=bend_xyz,
        wire_gap_lower_bound_mm=float(min(gap, default=floor)),
        wire_xyz_m=wire_xyz,
        turn_xyz_m=turn_xyz,
        crossover_xyz_m=crossover_xyz,
        same_layer_gap_lower_bound_mm=same_gap,
        groove_wall_lower_bound_mm=web,
        groove_xyz_m=web_xyz,
    )
