"""One-click cylindrical gradient design. All public request dimensions are in mm."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
import json
from time import perf_counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .assembly import AssemblyFeasibilityError, finalize_batch, validate_individual_former
from .batch import BatchConfig, build_layer_configs
from .config import Config, CONDUCTOR_MATERIAL_RESISTIVITY, apply_custom_shell_dims
from .design_state import validate_design_state
from .field_score import score_conductor
from .final_field import evaluate_final_conductor, load_final_current_path
from .gradient import run_gradient
from .leads import current_path_path, run_leads
from .manufacturing import BuildProfile, manufacturing_report, winding_screen
from .outputs import organize_outputs, relocate_paths, write_result_summary
from .paths import resolve_wire_stl_path
from .presets import config_to_preset
from .shell import run_shell
from .shell_marker import MarkerPlacementError


@dataclass
class Layer:
    axis: str
    radius_mm: float
    winding_length_mm: float
    roi_mm: tuple


@dataclass
class Request:
    layers: list[Layer]
    height_mm: float
    wire_mm: float
    bare_mm: float
    groove_height_mm: float
    groove_width_mm: float
    layer_gap_mm: float = 0
    material: str = "Cu"
    b0: str = "+y"
    max_error_pct: float | None = 5
    min_r2: float | None = None

    keys: bool = True
    markers: bool = True
    fasthenry: bool = False
    output_language: str = "en"
    custom_shell_halves: tuple[str, str] | None = None

    @property
    def profile(self):
        # The conductor radius is a geometric floor. Tighter-than-preferred
        # bends and thin webs affect ranking independently of physical contact.
        return BuildProfile(0, 0, 0, self.wire_mm / 2)

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        if values.get("min_r2") is not None:
            values.setdefault("max_error_pct", None)
        values["layers"] = [Layer(**layer) for layer in values["layers"]]
        values.pop("profile", None)  # Legacy fabrication settings were manual.
        return cls(**values)

    def configurations(self):
        self.profile.validate()
        if (self.max_error_pct is None) == (self.min_r2 is None):
            raise ValueError("Choose exactly one field tolerance.")
        if self.min_r2 is not None and not 0 <= self.min_r2 <= 1:
            raise ValueError("R² must be between zero and one.")
        if self.max_error_pct is not None and not (
            np.isfinite(self.max_error_pct) and self.max_error_pct >= 0
        ):
            raise ValueError("Maximum field error must be finite and nonnegative.")
        if not self.layers or any(layer.axis not in ("x", "y", "z") for layer in self.layers):
            raise ValueError("Choose gradient axes x, y or z.")
        if len({layer.axis for layer in self.layers}) != len(self.layers):
            raise ValueError("Each axis may be selected once.")
        if self.material not in CONDUCTOR_MATERIAL_RESISTIVITY:
            raise ValueError("Choose an available wire material.")
        positive = [self.height_mm, self.wire_mm, self.bare_mm, self.groove_height_mm, self.groove_width_mm]
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError("Dimensions must be finite and positive.")
        if not (self.bare_mm <= self.wire_mm <= min(self.groove_height_mm, self.groove_width_mm)):
            raise ValueError("The insulated wire must contain the bare wire and fit the groove.")
        cfg = Config(b0_direction=self.b0, output_language=self.output_language)
        if self.output_language not in ("en", "es"):
            raise ValueError("Choose output language en or es.")
        cfg.wire.conductor_width = self.wire_mm / 1000
        cfg.wire.bare_diameter_m = self.bare_mm / 1000
        cfg.wire.set_groove_dimensions(self.groove_height_mm / 1000, self.groove_width_mm / 1000)
        cfg.cylinder.height = self.height_mm / 1000
        cfg.winding.layer_gap_mm = self.layer_gap_mm / 1000
        cfg.fasthenry.material = self.material
        cfg.fasthenry.resistivity_ohm_m = CONDUCTOR_MATERIAL_RESISTIVITY[self.material]
        cfg.fasthenry.enabled = self.fasthenry
        cfg.num_levels = 12
        # A bounded design mesh for repeated solves. Final acceptance uses the actual
        # discretized path on independent, refined field grids.
        cfg.cylinder.n_circ, cfg.cylinder.n_long = 48, 20
        cfg.target.resol_radial, cfg.target.resol_angular = 5, 14
        rois, radii = [None] * 3, [None] * 3
        for layer in self.layers:
            if not 0 < layer.winding_length_mm <= self.height_mm:
                raise ValueError("Winding length must fit the cylinder height.")
            index = "xyz".index(layer.axis)
            rois[index] = tuple(v / 1000 for v in layer.roi_mm)
            radii[index] = layer.radius_mm / 1000
        batch = BatchConfig(
            base=cfg,
            axis_order=tuple(layer.axis for layer in self.layers),
            roi_dimensions=tuple(rois),
            outer_radii=tuple(radii),
            include_keys=self.keys,
            include_b0_markers=self.markers,
        )
        configs = build_layer_configs(batch)
        by_axis = {layer.axis: layer for layer in self.layers}
        for config in configs:
            if self.custom_shell_halves is not None:
                if len(configs) != 1 or len(self.custom_shell_halves) != 2:
                    raise ValueError("Custom shell halves require one gradient and two STL files in mm.")
                files = [str(Path(p).resolve(strict=True)) for p in self.custom_shell_halves]
                if files[0] == files[1]:
                    raise ValueError("Select two different shell halves.")
                expected = config.cylinder.radius, config.cylinder.height
                apply_custom_shell_dims(config, *files)
                if not np.allclose(
                    expected, (config.cylinder.radius, config.cylinder.height), atol=2e-5, rtol=0
                ):
                    raise ValueError(
                        "Entered outer radius or height differs from the custom STL dimensions."
                    )
            if max(config.target.rx, config.target.ry) >= config.shell_inner_radius:
                raise ValueError(f"{config.axis_label} ROI must fit its bore.")
            config.cylinder.mesh_length_factor = (
                by_axis[config.gradient_axis].winding_length_mm / self.height_mm
            )
            config.shell.b0_marker = len(configs) == 1 and self.markers
        return batch, configs


def _save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    pending.replace(path)


def _screen(base, factor, levels, root, cache):
    cfg = deepcopy(base)
    cfg.tikhonov_factor, cfg.num_levels = float(factor), int(levels)
    cfg.output_dir = str(root)
    solution, metrics, _ = run_gradient(cfg, continuous_cache=cache, screening=True)
    geom = metrics["geometry_report"]
    wire = resolve_wire_stl_path(cfg.output_dir, cfg.gradient_axis, factor, levels)
    row = dict(
        factor=float(factor),
        levels=int(levels),
        directory=str(root),
        geometry=geom["status"],
        geometry_report=metrics["geometry_report_path"],
    )
    if geom["status"] != "valid":
        row["reason"] = (
            "Unresolved return paths"
            if geom["return_path_distribution"]["status"] == "unresolved"
            else f"{geom['collision_sites']} wire interference sites"
        )
        row["status"] = "geometry_rejected"
        return row
    slope, error = metrics["slope_mTmA"], metrics["mean_rel_err_layout_pct"]
    if not np.all(np.isfinite([slope, error])):
        raise ValueError("Nonfinite screening metrics")
    row.update(status="screened", slope=float(slope), error=float(error), wire=wire)
    # Estimate contour pitch near high current density from the continuous solution.
    part = solution.coil_parts[0]
    row.update(winding_screen(part.wire_path.v.T, cfg))
    density = getattr(part, "current_density", None)
    if density is not None:
        high = np.percentile(np.linalg.norm(density, axis=1), 95)
        if high > 0:
            row["estimated_pitch_mm"] = float(1000 * abs(part.contour_step) / high)
    return row


def _finalist(cfg, row, req):
    wire = row["wire"]
    validate_design_state(wire, cfg)
    final, _, _ = run_leads(cfg, input_stl=wire, min_bend_m=req.profile.bend_radius_mm / 1000)
    path, axis, b0 = load_final_current_path(final, wire_stl=wire)
    with np.load(current_path_path(final), allow_pickle=False) as saved:
        check = manufacturing_report(cfg, req.profile, path, saved["groove_rings"], advisory_web=True)
    # Dimensionless winding preferences saturate once clearances are generous.
    # A conservative web bound alone cannot establish actual interference.
    d = req.wire_mm
    check["winding_margin"] = (
        sum(
            (
                min(
                    1,
                    max(0, check["same_layer_gap_lower_bound_mm"]) / max(0.1 * d, req.groove_width_mm - d),
                ),
                min(1, max(0, check["wire_gap_lower_bound_mm"]) / (0.1 * d)),
                min(1, max(0, check["groove_wall_lower_bound_mm"]) / (0.1 * d)),
                min(1, (check["bend_radius_mm"] or float("inf")) / (1.5 * d)),
            )
        )
        / 4
    )
    row["manufacturing"] = check
    if not check["passed"]:
        row.update(status="manufacturing_rejected", reason=" ".join(check["problems"]))
        return
    report = score_conductor(
        path,
        axis,
        b0,
        (cfg.target.rx, cfg.target.ry, cfg.target.rz),
        min_r2=req.min_r2,
        max_error_pct=req.max_error_pct,
    )
    row["field"] = report
    row["final"] = final
    if report["status"] != "passed":
        score = report["passes"][-1]
        threshold = (
            f"R² ≥ {req.min_r2:g}" if req.min_r2 is not None else f"peak error ≤ {req.max_error_pct:g}%"
        )
        row.update(
            status="field_" + report["status"],
            reason=f"Peak error {score['peak_error_pct']:.4g}%, R² {score['volume_r2']:.6g}; requested {threshold}.",
        )
        return
    score = report["passes"][-1]
    eta = abs(score["slope_mT_per_m_per_A"])
    resistance = (
        cfg.fasthenry.resistivity_ohm_m
        * np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        / cfg.electrical_cross_section_area
    )
    row.update(
        status="verified_field_and_winding",
        final=final,
        efficiency=eta,
        positive_gradient_current=(
            "path start to end" if score["slope_mT_per_m_per_A"] > 0 else "path end to start"
        ),
        terminal_start_xyz_m=path[0].tolist(),
        terminal_end_xyz_m=path[-1].tolist(),
        power_per_gradient_squared=float(resistance / eta**2),
    )


def ranked(rows):
    remaining = list(rows)
    while remaining:
        best = max(r["efficiency"] for r in remaining)
        tied = [r for r in remaining if r["efficiency"] >= 0.98 * best]
        winner = min(
            tied,
            key=lambda r: (
                -r["manufacturing"].get("winding_margin", 0),
                -r["manufacturing"]["same_layer_gap_lower_bound_mm"],
                r["field"]["passes"][-1]["peak_error_pct"],
                r["power_per_gradient_squared"],
                r["directory"],
            ),
        )
        yield winner
        remaining.remove(winner)


def _candidate_config(base, row):
    cfg = deepcopy(base)
    cfg.output_dir, cfg.tikhonov_factor, cfg.num_levels = row["directory"], row["factor"], row["levels"]
    if row.get("alternative_routing"):
        _alternative_routing(cfg, row["alternative_routing"])
    return cfg


def _alternative_routing(cfg, variant):
    if variant in ("offset_low", "offset_high"):
        cfg.winding.pot_offset_factor = 0.25 if variant == "offset_low" else 0.75
        return
    if variant == "bend":
        cfg.winding.cut_width = 4 * cfg.wire.conductor_width
        cfg.winding.smooth_factor = 5
        cfg.winding.normal_shift_smooth = [9, 9, 9]
        return
    # A second routing family from the documented three-axis assembly campaign.
    if cfg.gradient_axis in ("x", "y"):
        cfg.winding.cut_width = 1.5 * cfg.wire.conductor_width
        cfg.winding.normal_shift_smooth = [1, 1, 3]
    if cfg.gradient_axis == "y":
        cfg.winding.min_loop_signif = 15
        cfg.advanced.cut_plane_definition = "B0"
    else:
        cfg.advanced.connection_cut_side = "low"


def _mold(base, row):
    cfg = _candidate_config(base, row)
    final = evaluate_final_conductor(cfg, row["wire"], row["final"], cfg.output_dir)
    _, molds = run_shell(
        cfg, wire_with_leads_stl=row["final"], output_dir=cfg.output_dir, clean_custom_halves=True
    )
    if not molds or not all(Path(p).is_file() for p in molds):
        raise RuntimeError("Missing mold export")
    moves = organize_outputs(cfg.output_dir, language=cfg.output_language)
    row.update(relocate_paths(row, moves))
    row["molds"] = relocate_paths(list(molds), moves)
    row["cad_validation"] = validate_individual_former(cfg, SimpleNamespace(output_dir=cfg.output_dir))
    row["field_plots"] = relocate_paths(final["field_plots"], moves)
    row["metrics_path"] = write_result_summary(cfg.output_dir, language=cfg.output_language)
    _save(Path(cfg.output_dir) / "design_preset.json", config_to_preset(cfg, source="auto_design"))
    row["status"] = "mold_verified"


def _field_loss(row, req):
    score = row["field"]["passes"][-1]
    return 1 - score["volume_r2"] if req.min_r2 is not None else score["peak_error_pct"]


def _refine_factor(parent, observations, req, cycle):
    """Fit a local parabola in log regularization only across a measured valley."""
    x = np.log10(parent["factor"])
    points = [
        (np.log10(r["factor"]), _field_loss(r, req))
        for r in observations
        if "field" in r
        and abs(r["levels"] / parent["levels"] - 1) <= 0.25
        and r.get("alternative_routing") == parent.get("alternative_routing")
    ]
    left = max((p for p in points if p[0] < x), default=None)
    right = min((p for p in points if p[0] > x), default=None)
    failed = parent["status"] in ("field_failed", "field_unresolved")
    if failed and left and right:
        y = _field_loss(parent, req)
        if y < min(left[1], right[1]):
            a, b, _ = np.polyfit([left[0] - x, 0, right[0] - x], [left[1], y, right[1]], 2)
            delta = -b / (2 * a)
            if abs(delta) > 0.01:
                return 10 ** (x + delta)
    # Bracket the best point from both sides, halving observed intervals.
    direction = -1 if (cycle % 2 == 0) == failed else 1
    neighbor = left if direction < 0 else right
    if neighbor and abs(neighbor[0] - x) > 0.02:
        return 10 ** ((neighbor[0] + x) / 2)
    return 10 ** (x + direction * 0.7 / (1 + cycle // 2))


def _proposals(cfg, req, leaders):
    """Interleave local improvement with broad, non-repeating log-scale exploration."""
    length = cfg.cylinder.height * cfg.cylinder.mesh_length_factor * 1000
    radius = cfg.cylinder_design_radius * 1000
    pitch = max(req.groove_width_mm, req.wire_mm)
    # Two axial halves share the winding length. Reserve room for return paths
    # and use the smaller of the axial and circumferential packing estimates.
    capacity = max(4, int(min(length / 2, np.pi * radius) / pitch))
    center = max(4, round(capacity * 0.42))
    step = 2 if cfg.gradient_axis == "z" else 1
    capacity -= capacity % step

    def count(n):
        return max(4, min(capacity, round(n / step) * step))

    # Start at practical densities, then calibrate against the solved current density.
    seeds = [(100, 1), (30, 0.86), (500, 1.15)]
    if max(cfg.target.rx, cfg.target.ry) / cfg.shell_inner_radius < 0.75:
        seeds = [(cfg.tikhonov_factor, 1), (100, 0.92), (20000, 1.15)]
    seen = set()
    index = 0
    while True:
        if index < len(seeds):
            factor, scale = seeds[index]
            n, route = count(center * scale), False
        else:
            phase = (index - len(seeds)) % 4
            if leaders and phase < 3:
                parent = leaders[0 if phase != 2 else min(1, len(leaders) - 1)]
                factor, n = parent["factor"], parent["levels"]
                route = parent.get("alternative_routing", False)
                cycle = (index - len(seeds)) // 4
                distance = 1 + (cycle // 2) % 3
                if phase == 0:
                    # Explore both sides of a contour boundary, retaining the solve.
                    crowded = parent["status"] in (
                        "manufacturing_rejected",
                        "geometry_rejected",
                        "mold_rejected",
                        "mold_error",
                    )
                    direction = -1 if (cycle % 2 == 0) == crowded else 1
                    n = count(n + direction * step * distance)
                elif phase == 1:
                    factor = _refine_factor(parent, leaders, req, cycle)
                elif cycle % 2:
                    # Hold the best solve and count fixed to isolate quantization effects.
                    parent = leaders[0]
                    factor, n = parent["factor"], parent["levels"]
                    route = ("offset_low", "offset_high")[(cycle // 2) % 2]
                else:
                    measured = parent.get("estimated_pitch_mm", pitch)
                    n = count(n * np.clip(0.9 * measured / pitch, 0.78, 1.25))
                    route = (False, True, "bend")[cycle % 3]
            else:
                factor, n, route = 0, 0, False
        index += 1
        key = (round(float(factor), 8), n, route)
        if n and key in seen and leaders:
            # If the optimum remains in the same bracket, refine nearer the
            # incumbent instead of repeatedly abandoning it for a distant trial.
            top = leaders[0]
            x = np.log10(top["factor"])
            delta = (1 if index % 2 else -1) * 0.35 / (1 + index // 8)
            key = (round(10 ** (x + delta), 8), top["levels"], top.get("alternative_routing", False))
        if not n or key in seen or not 0.001 <= key[0] <= 1e7:
            # Irrational increments sample the whole box without locking level count to factor.
            factor = 10 ** (-1 + 6 * ((index * 0.61803398875) % 1))
            fraction = (index * 0.41421356237) % 1
            # Widen coverage after the initial campaign, including sparse escape
            # routes for crowded coils and higher densities for generous spacing.
            n = count(
                4 + (capacity - 4) * fraction
                if index > 24 and index % 3 == 0
                else center * (0.76 + 0.54 * fraction)
            )
            if step == 2 and index > 24 and index % 5 == 0:
                n = max(5, n - 1) if capacity >= 6 else n
            route = (False, False, True, "bend")[index // 4 % 4]
            key = (round(factor, 8), n, route)
        if key not in seen:
            if len(seen) >= 4096:
                seen = {(r["factor"], r["levels"], r.get("alternative_routing", False)) for r in leaders}
            seen.add(key)
            yield key


def _shortlist(rows, req):
    passed = [r for r in rows if r["status"] == "mold_verified"]

    def distance(row):
        if "field" in row:
            limit = 1 - req.min_r2 if req.min_r2 is not None else req.max_error_pct
            miss = _field_loss(row, req) - limit
            score = row["field"]["passes"][-1]
            return (0, max(0, miss), -abs(score.get("slope_mT_per_m_per_A", 0)))
        return (
            1,
            row.get("manufacturing", {}).get("max_shortfall_mm", float("inf")),
            row.get("error", float("inf")),
        )

    misses = [r for r in rows if r["status"] != "mold_verified"]
    return (list(ranked(passed)) + sorted(misses, key=distance))[:5]


def _discard(folder, axis_root):
    import shutil

    folder = Path(folder)
    if (
        axis_root.is_symlink()
        or folder.is_symlink()
        or folder.resolve().parent != axis_root.resolve()
        or not folder.name.startswith("candidate-")
        or not folder.name[10:].isdigit()
    ):
        raise ValueError("Refusing to remove a directory outside this search.")
    if folder.exists():
        shutil.rmtree(folder)


def _search(base, req, axis_root, rows, record, stats):
    cache = {}
    previous = None
    for index, (factor, levels, route) in enumerate(_proposals(base, req, rows), 1):
        folder = axis_root / f"candidate-{index:06}"
        row = dict(factor=factor, levels=levels, directory=str(folder), alternative_routing=route)
        print(f"{base.axis_label} #{index} · Tikhonov={factor:.6g}, levels={levels}", flush=True)
        if previous != (factor, route):
            cache.clear()
            previous = factor, route
        # Record the one staging directory so forced GUI shutdown can remove it.
        stats["working"] = folder.name
        record()
        stage = "screen"
        try:
            cfg = _candidate_config(base, row)
            row.update(_screen(cfg, factor, levels, folder, cache))
            if row["status"] == "screened":
                stage = "finalist"
                stats["terminals"] += 1
                _finalist(cfg, row, req)
            if row["status"] == "verified_field_and_winding":
                verified = [r for r in rows if r["status"] == "mold_verified"]
                if len(verified) == 5 and row not in list(ranked(verified + [row]))[:5]:
                    row["status"] = "outperformed"
                else:
                    stage = "mold"
                    _mold(base, row)
        except AssemblyFeasibilityError as exc:
            row.update(status="mold_rejected", reason=str(exc))
        except (
            ValueError,
            RuntimeError,
            IndexError,
            FloatingPointError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ) as exc:
            row.update(status=stage + "_error", reason=str(exc))
        except BaseException:
            _discard(folder, axis_root)
            raise
        finally:
            stats.pop("working", None)
        stats["evaluated"] += 1
        outcomes = stats.setdefault("outcomes", {})
        outcomes[row["status"]] = outcomes.get(row["status"], 0) + 1
        stats["last"] = dict(levels=levels, factor=factor, status=row["status"], reason=row.get("reason"))
        pool = rows + [row]
        rows[:] = _shortlist(pool, req)
        record()
        for discarded in pool:
            if discarded not in rows:
                _discard(discarded["directory"], axis_root)
        print(row["status"], row.get("reason", ""), flush=True)
        yield [r for r in rows if r["status"] == "mold_verified"]


def _summary(report, root):
    spanish = report["request"]["output_language"] == "es"
    lines = ["Diseño automático" if spanish else "Auto Design"]
    choices = report.get("selected", {})
    for axis, rows in report["axes"].items():
        stats = report["stats"][axis]
        total, terminals = stats["evaluated"], stats["terminals"]
        molds = sum(r["status"] == "mold_verified" for r in rows)
        counts = (
            f"{total} candidatos, {terminals} evaluaciones con terminales, {molds} moldes verificados"
            if spanish
            else f"{total} candidates, {terminals} terminal evaluations, {molds} verified molds"
        )
        lines.append(f"G{axis.upper()} · {counts}")
        selected = next((r for r in rows if axis in choices and r["directory"] == choices[axis]), None)
        for rank, row in enumerate(rows, 1):
            if "factor" not in row:
                continue
            details = ""
            if "field" in row:
                score = row["field"]["passes"][-1]
                details = (
                    f" · {score.get('slope_mT_per_m_per_A', 0):.4g} mT/m/A · "
                    f"R² {score.get('volume_r2', 0):.6f} · {score['peak_error_pct']:.3f}%"
                )
            lines.append(
                f"#{rank} · {Path(row['directory']).name} · Tk {row['factor']:.6g} · "
                f"{row['levels']} levels · {row['status']}{details}"
            )
        if selected:
            field = selected["field"]["passes"][-1]
            build = selected["manufacturing"]
            bend = build["bend_radius_mm"]
            bend_text = f"{bend:.3f} mm" if bend is not None else "∞"
            stats = (
                f"{field['slope_mT_per_m_per_A']:.4g} mT/m/A, R² {field['volume_r2']:.6f}, "
                f"{field['peak_error_pct']:.3f}%, {build['wire_gap_lower_bound_mm']:.3f} mm, {bend_text}"
            )
            labels = (
                "pendiente, R², error pico, separación, radio de curvatura"
                if spanish
                else "slope, volume R², peak error, wire gap lower bound, bend radius"
            )
            lines.append(f"G{axis.upper()} ({labels}): {stats}")
        elif molds:
            lines.append("Molde individual disponible." if spanish else "Individual mold available.")
        else:
            # Prioritize candidates that reached CAD, then field, then geometry.
            rejected = [r for r in rows if r["status"] in ("field_failed", "field_unresolved")]
            if rejected:
                req = report["request"]

                def miss(r):
                    s = r["field"]["passes"][-1]
                    return (
                        max(0, req["min_r2"] - s["volume_r2"])
                        if req["min_r2"] is not None
                        else max(0, s["peak_error_pct"] - req["max_error_pct"])
                    )

                closest = min(rejected, key=miss)
            else:
                candidates = sorted(
                    (r for r in rows if r.get("reason")),
                    key=lambda r: (
                        {
                            "mold_error": 0,
                            "mold_rejected": 0,
                            "manufacturing_rejected": 1,
                            "finalist_error": 2,
                        }.get(r["status"], 3),
                        r.get("manufacturing", {}).get("max_shortfall_mm", 0),
                    ),
                )
                closest = next(iter(candidates), {})
            lines.append(
                closest.get("reason") or ("Sin diseño verificado." if spanish else "No verified design.")
            )
    if report.get("status") == "no_verified_design":
        lines.append(
            "Ningún diseño verificado. Se conservaron los resultados más cercanos."
            if spanish
            else "No verified design. Closest results kept."
        )
    if report["assembly_attempts"] and not choices:
        lines.append(report["assembly_attempts"][-1]["reason"])
    if choices:
        for axis, directory in choices.items():
            row = next(r for r in report["axes"][axis] if r["directory"] == directory)
            lines.extend(row.get("molds", []))
        if report.get("assembly"):
            lines.extend(report["assembly"].get("part_paths", {}).values())
        lines.append(
            "Selección entre candidatos verificados."
            if spanish
            else "Selected by verified efficiency, then winding clearance within the 2% efficiency band."
        )
    lines.append(str(root / "auto_design.json"))
    return "\n".join(lines)


def design(req, output_dir, *, max_trials=None, on_progress=None):
    if max_trials is not None and max_trials < 1:
        raise ValueError("max_trials must be positive")
    batch, configs = req.configurations()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(f.name not in (".job_status.json", ".job_status.json.tmp", ".finish") for f in root.iterdir()):
        raise FileExistsError(f"Auto Design requires a new study directory: {root}")
    manifest = root / "auto_design.json"
    # Reserve once. Concurrent or repeated launches cannot mix candidate directories.
    with manifest.open("x", encoding="utf8") as handle:
        json.dump({"status": "starting"}, handle)
    batch.output_dir = str(root)
    report = dict(status="running", request=asdict(req), axes={}, stats={}, assembly_attempts=[])

    start = perf_counter()

    def record():
        report["elapsed_seconds"] = perf_counter() - start
        if len(configs) == 1:
            board = report["axes"].get(configs[0].gradient_axis, [])
            if board and board[0]["status"] == "mold_verified":
                report["selected"] = {configs[0].gradient_axis: board[0]["directory"]}
        _save(manifest, report)

    try:
        searches = []
        choices = [[] for cfg in configs]
        for cfg in configs:
            rows = report["axes"][cfg.gradient_axis] = []
            stats = report["stats"][cfg.gradient_axis] = dict(evaluated=0, terminals=0)
            searches.append(_search(cfg, req, root / cfg.axis_label, rows, record, stats))
        record()
        try:
            while not (root / ".finish").exists():
                for i, search in enumerate(searches):
                    choices[i] = next(search)
                    axis = configs[i].gradient_axis
                    board = report["axes"][axis]
                    if on_progress:
                        on_progress(
                            axis,
                            report["stats"][axis]["evaluated"],
                            "leaders",
                            [
                                (
                                    r["levels"],
                                    r["factor"],
                                    r["status"],
                                    r.get("field", {}).get("passes", [{}])[-1],
                                )
                                for r in board
                            ],
                        )
                    if choices[i]:
                        best = choices[i][0]
                        print(
                            f"Best: {best['efficiency']:.5g} mT/m/A · {best['levels']} levels", flush=True
                        )
                    report["summary"] = _summary(report, root)
                    (root / "Summary.txt").write_text(report["summary"] + "\n", encoding="utf8")
                    record()
                    if (root / ".finish").exists():
                        break
                if (
                    max_trials is not None
                    and report["stats"][configs[0].gradient_axis]["evaluated"] >= max_trials
                ):
                    break
        except KeyboardInterrupt:
            pass
        choices = [
            [row for row in rows if row["status"] == "mold_verified"] for rows in report["axes"].values()
        ]
        # Prefer the strongest weakest axis. Preserve the individual shortlist order in ties.
        combinations = list(product(*choices))
        combinations.sort(key=lambda group: -min(r["efficiency"] for r in group) if len(group) > 1 else 0)
        for group in combinations:
            if len(group) > 1:
                try:
                    report["assembly"] = finalize_batch(
                        batch,
                        [_candidate_config(c, r) for c, r in zip(configs, group)],
                        [SimpleNamespace(output_dir=r["directory"]) for r in group],
                    )
                except (AssemblyFeasibilityError, MarkerPlacementError) as exc:
                    report["assembly_attempts"].append(
                        dict(candidates=[r["directory"] for r in group], reason=str(exc))
                    )
                    record()
                    continue
            report["selected"] = {c.gradient_axis: r["directory"] for c, r in zip(configs, group)}
            report["status"] = "complete"
            break
        else:
            report["status"] = "no_verified_design"
        report["summary"] = _summary(report, root)
        (root / "Summary.txt").write_text(report["summary"] + "\n", encoding="utf8")
    except KeyboardInterrupt:
        report["status"] = "cancelled"
        raise
    except Exception as exc:
        report.update(status="error", reason=str(exc))
        raise
    finally:
        record()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Auto Design request JSON saved by the GUI")
    parser.add_argument("--output-dir", required=True, type=Path, help="New study directory")
    parser.add_argument("--max-trials", type=int, help="Optional per-axis limit for unattended comparisons")
    args = parser.parse_args(argv)
    if args.max_trials is not None and args.max_trials < 1:
        parser.error("--max-trials must be positive")
    try:
        data = json.loads(args.request.read_text(encoding="utf8"))
        req = Request.from_dict(data.get("request", data))
        report = design(
            req, args.output_dir, **({"max_trials": args.max_trials} if args.max_trials else {})
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Auto Design: {exc}\n")
    print(report["status"], report["summary"], sep="\n")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    import sys

    # The report file retains Unicode even in redirected legacy Windows consoles.
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
