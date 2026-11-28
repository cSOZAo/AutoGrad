"""One-click cylindrical gradient design. All public request dimensions are in mm."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field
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
    profile: BuildProfile = field(default_factory=BuildProfile)
    keys: bool = True
    markers: bool = True
    fasthenry: bool = False
    output_language: str = "en"
    custom_shell_halves: tuple[str, str] | None = None

    @classmethod
    def from_dict(cls, data):
        values = dict(data)
        if values.get("min_r2") is not None:
            values.setdefault("max_error_pct", None)
        values["layers"] = [Layer(**layer) for layer in values["layers"]]
        values["profile"] = BuildProfile(**values.get("profile", {}))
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


def _promote(rows, limit):
    if not rows:
        return []
    orders = [
        sorted(rows, key=lambda r: (r.get("estimated_shortfall_mm", 0), -abs(r["slope"]))),
        sorted(rows, key=lambda r: -abs(r["slope"])),
        sorted(rows, key=lambda r: r["error"]),
        sorted(rows, key=lambda r: (-r.get("estimated_pitch_mm", 0), r["levels"])),
    ]
    chosen = []
    for group in zip(*orders):
        for row in group:
            if row not in chosen:
                chosen.append(row)
                if len(chosen) == limit:
                    return chosen
    return chosen


def _finalist(cfg, row, req):
    wire = row["wire"]
    validate_design_state(wire, cfg)
    final, _, _ = run_leads(cfg, input_stl=wire, min_bend_m=req.profile.bend_radius_mm / 1000)
    path, axis, b0 = load_final_current_path(final, wire_stl=wire)
    with np.load(current_path_path(final), allow_pickle=False) as saved:
        check = manufacturing_report(cfg, req.profile, path, saved["groove_rings"])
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
    _, molds = run_shell(cfg, wire_with_leads_stl=row["final"], output_dir=cfg.output_dir)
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


def _search(base, req, axis_root, rows, record, shortlist_size):
    factors = sorted({1.0, 100.0, base.tikhonov_factor, 20000.0, 1e6 if base.gradient_axis == "z" else 1e5})
    seen = set()

    def trial(factor, levels, cache, *, alternate=False):
        key = float(factor), int(levels), alternate
        if key in seen:
            return None
        seen.add(key)
        start = perf_counter()
        folder = axis_root / f"candidate-{len(seen):03}"
        print(f"{base.axis_label} candidate {len(seen)}: Tikhonov={factor:g}, levels={levels}", flush=True)
        try:
            settings = deepcopy(base)
            if alternate:
                _alternative_routing(settings, alternate)
            row = _screen(settings, factor, levels, folder, cache)
            row["alternative_routing"] = alternate
            if row.get("coil_turn_gap_mm") is not None:
                bend = row["coil_bend_radius_mm"]
                row["estimated_shortfall_mm"] = max(
                    0.0,
                    req.profile.turn_gap_mm - row["coil_turn_gap_mm"],
                    req.profile.bend_radius_mm - bend if bend is not None else 0.0,
                )
        except (ValueError, RuntimeError, IndexError, FloatingPointError) as exc:
            row = dict(
                status="screen_error", factor=key[0], levels=key[1], directory=str(folder), reason=str(exc)
            )
        row["screen_seconds"] = perf_counter() - start
        rows.append(row)
        record()
        return row

    for factor in factors:
        cache = {}
        seed = trial(factor, base.num_levels, cache)
        pitch = (seed or {}).get("estimated_pitch_mm")
        wanted = max(
            req.wire_mm + req.profile.turn_gap_mm, req.groove_width_mm + req.profile.groove_wall_mm
        )
        knee = int(np.clip(base.num_levels * pitch / wanted, 6, 24)) if pitch else 16
        levels = list(dict.fromkeys([6, knee, (6 + knee) // 2, 9, 20]))
        for level in [n for n in levels if n != base.num_levels][:3]:
            trial(factor, level, cache)
    cache.clear()
    valid = [r for r in rows if r["status"] == "screened"]
    if len(valid) < 3:
        for factor in (base.tikhonov_factor, 100.0, 20000.0):
            cache = {}
            for count in (6, 9):
                trial(factor, count, cache, alternate=True)
    valid = [r for r in rows if r["status"] == "screened"]
    seeds = _promote(valid, 2) or sorted(rows, key=lambda r: r["levels"])[:2]
    refinements = {}
    for r in seeds:
        idx = factors.index(r["factor"])
        for f, n in (
            (r["factor"], r["levels"] - 1),
            (r["factor"], r["levels"] + 1),
            (np.sqrt(r["factor"] * factors[idx - 1]) if idx else r["factor"] / 3, r["levels"]),
            (
                np.sqrt(r["factor"] * factors[idx + 1]) if idx + 1 < len(factors) else r["factor"] * 3,
                r["levels"],
            ),
        ):
            refinements.setdefault((float(f), r.get("alternative_routing", False)), []).append(max(2, n))
    for (factor, alternate), counts in refinements.items():
        cache = {}
        for n in counts:
            trial(factor, n, cache, alternate=alternate)
    cache.clear()
    candidates = _promote([r for r in rows if r["status"] == "screened"], len(rows))
    verified = []

    def verify(row):
        cfg = _candidate_config(base, row)
        try:
            _finalist(cfg, row, req)
        except (ValueError, RuntimeError, IndexError, FloatingPointError) as exc:
            row.update(status="finalist_error", reason=str(exc))
        record()
        if row["status"] == "verified_field_and_winding":
            verified.append(row)

    for row in candidates[:8]:
        verify(row)
        if len(verified) >= 6:
            break
    if verified:
        # Check the middle of a measured pass/fail bracket. Sparse turns can pass
        # while a high-slope crowded design fails, leaving useful intermediate slopes.
        passing = max(verified, key=lambda r: r["efficiency"])
        above = [
            r
            for r in rows
            if r["status"] == "manufacturing_rejected" and r["levels"] > passing["levels"] + 1
        ]
        if above:
            upper = min(r["levels"] for r in above)
            midpoint = (upper + passing["levels"]) // 2
            for n in (midpoint, midpoint + 1):
                variant = passing.get("alternative_routing", False)
                candidate = next(
                    (
                        r
                        for r in rows
                        if r["factor"] == passing["factor"]
                        and r["levels"] == n
                        and r.get("alternative_routing", False) == variant
                    ),
                    None,
                )
                if candidate is None:
                    candidate = trial(passing["factor"], n, {}, alternate=variant)
                if candidate is not None and candidate["status"] == "screened":
                    verify(candidate)
    if not verified and candidates:
        # A valid pre-lead winding can fail after cutting, winding checks or field
        # refinement. Try a second connection geometry on a few sparse candidates.
        for factor in (base.tikhonov_factor, 100.0):
            cache = {}
            for n in (6, 9):
                row = trial(factor, n, cache, alternate=True)
                if row is not None and row["status"] == "screened":
                    verify(row)
    if not verified and any(r.get("manufacturing") for r in rows):
        cache = {}
        for n in (6, 9, 12):
            row = trial(base.tikhonov_factor, n, cache, alternate="bend")
            if row is not None and row["status"] == "screened":
                verify(row)
    selected = []

    def try_molds(finalists):
        for row in ranked(finalists):
            try:
                _mold(base, row)
                selected.append(row)
            except AssemblyFeasibilityError as exc:
                row.update(status="mold_rejected", reason=str(exc))
            except (ValueError, RuntimeError) as exc:
                row.update(status="mold_error", reason=str(exc))
            record()
            if len(selected) >= shortlist_size:
                break

    try_molds(verified)
    if verified and not selected:
        # The finished STL can clip an otherwise valid cable at a bend.
        # Promote up to three additional windings before exhausting the budget.
        reserve = _promote([r for r in rows if r["status"] == "screened"], 3)
        for row in reserve:
            verify(row)
        try_molds([r for r in reserve if r["status"] == "verified_field_and_winding"])
    return selected


def _summary(report, root):
    spanish = report["request"]["output_language"] == "es"
    lines = ["Diseño automático" if spanish else "Auto Design"]
    choices = report.get("selected", {})
    for axis, rows in report["axes"].items():
        terminals = sum("manufacturing" in r or r["status"] == "finalist_error" for r in rows)
        molds = sum(r["status"] == "mold_verified" for r in rows)
        counts = (
            f"{len(rows)} candidatos, {terminals} evaluaciones con terminales, {molds} moldes verificados"
            if spanish
            else f"{len(rows)} candidates, {terminals} terminal evaluations, {molds} verified molds"
        )
        lines.append(f"G{axis.upper()} · {counts}")
        selected = next((r for r in rows if axis in choices and r["directory"] == choices[axis]), None)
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


def design(req, output_dir):
    batch, configs = req.configurations()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(f.name not in (".job_status.json", ".job_status.json.tmp") for f in root.iterdir()):
        raise FileExistsError(f"Auto Design requires a new study directory: {root}")
    manifest = root / "auto_design.json"
    # Reserve once. Concurrent or repeated launches cannot mix candidate directories.
    with manifest.open("x", encoding="utf8") as handle:
        json.dump({"status": "starting"}, handle)
    batch.output_dir = str(root)
    report = dict(status="running", request=asdict(req), axes={}, assembly_attempts=[])

    start = perf_counter()

    def record():
        report["elapsed_seconds"] = perf_counter() - start
        _save(manifest, report)

    try:
        choices = []
        for cfg in configs:
            rows = report["axes"][cfg.gradient_axis] = []
            choices.append(
                _search(cfg, req, root / cfg.axis_label, rows, record, 3 if len(configs) > 1 else 1)
            )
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
    args = parser.parse_args(argv)
    try:
        req = Request.from_dict(json.loads(args.request.read_text(encoding="utf8")))
        report = design(req, args.output_dir)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Auto Design: {exc}\n")
    print(report["status"], report["summary"], sep="\n")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    import sys

    # The report file retains Unicode even in redirected legacy Windows consoles.
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
