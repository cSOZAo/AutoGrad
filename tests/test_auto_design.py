from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest

from halbach_coils.coilgen import auto_design as auto
from halbach_coils.coilgen.manufacturing import BuildProfile, _bend, manufacturing_report
from halbach_coils.gui.jobs import write_job_status


def request(*axes):
    return auto.Request(
        [auto.Layer(a, 39 + 8 * i, 160, (15, 16, 17)) for i, a in enumerate(axes)], 170, 1.5, 1.3, 3, 1.6
    )


def test_geometry_and_bare_area_are_fixed():
    req = request("z", "x")
    batch, cfgs = auto.Request.from_dict(asdict(req)).configurations()
    assert [c.gradient_axis for c in cfgs] == ["z", "x"]
    for cfg, layer in zip(cfgs, req.layers):
        assert cfg.cylinder.radius == layer.radius_mm / 1000
        assert cfg.cylinder.height * cfg.cylinder.mesh_length_factor == pytest.approx(0.160)
        assert cfg.electrical_cross_section_area == pytest.approx(np.pi * (0.0013 / 2) ** 2)
        assert cfg.wire.conductor_width == 0.0015
    with pytest.raises(ValueError):
        replace(req, layers=[auto.Layer("z", 39, 180, (15, 16, 17))]).configurations()
    with pytest.raises(ValueError):
        replace(req, bare_mm=2).configurations()


def test_bend_radius_is_measured_in_physical_units():
    angles = np.linspace(0, 1.3, 400)
    arc = np.column_stack((0.02 * np.cos(angles), 0.02 * np.sin(angles), angles * 0))
    radius, point = _bend(arc, 0.002)
    assert radius == pytest.approx(20, rel=0.002)
    assert np.linalg.norm(point) == pytest.approx(0.02, rel=0.0001)


def test_cached_contours_are_independent_of_trial_order(tmp_path):
    example = Path(__file__).resolve().parents[1] / "halbach_coils/assets/auto_design_example.json"
    _, (cfg,) = auto.Request.from_dict(json.loads(example.read_text(encoding="utf8"))).configurations()
    cfg.cylinder.n_circ, cfg.cylinder.n_long = 32, 12
    cfg.target.resol_radial, cfg.target.resol_angular = 4, 10
    answers = {}
    for run, levels in enumerate(((6, 12), (12, 6))):
        cache = {}
        for n in levels:
            folder = tmp_path / f"{run}-{n}"
            row = auto._screen(cfg, 2500, n, folder, cache)
            assert row["status"] == "screened"
            with np.load(next(folder.glob("*_lead_reference.npz"))) as reference:
                coords = reference["path"]
            if n in answers:
                np.testing.assert_allclose(coords, answers[n], atol=1e-12, rtol=0)
            else:
                answers[n] = coords


def test_close_parallel_turns_fail_positive_gap_and_groove_web():
    _, (cfg,) = request("x").configurations()
    z = np.linspace(-0.09, 0.09, 120)
    a = np.column_stack((0 * z + 0.039, 0 * z, z))
    b = np.column_stack((0 * z + 0.039, 0 * z + 0.00155, z[::-1]))
    path = np.concatenate((a, b))
    angle = np.arange(16) * 2 * np.pi / 16
    rings = path[:, None] + 0.0008 * np.column_stack((np.cos(angle), np.sin(angle), angle * 0))
    result = manufacturing_report(cfg, BuildProfile(0.1, 0, 0.1, 1), path, rings)
    assert result["wire_gap_lower_bound_mm"] == pytest.approx(0.05)
    assert result["wire_xyz_m"] is not None
    assert result["groove_wall_lower_bound_mm"] < 0.1
    assert any("Wire gap" in s for s in result["problems"])
    assert any("Groove wall" in s for s in result["problems"])


def test_shortlist_prefers_gap_inside_fixed_band():
    def row(eta, gap):
        return dict(
            efficiency=eta,
            manufacturing={"same_layer_gap_lower_bound_mm": gap},
            field={"passes": [{"peak_error_pct": 1}]},
            power_per_gradient_squared=1,
            directory=str(eta),
        )

    assert [r["efficiency"] for r in auto.ranked([row(97, 5), row(98.5, 2), row(100, 1)])] == [
        98.5,
        100,
        97,
    ]


def test_selection_retries_mold_and_joint_assembly(monkeypatch, tmp_path):
    req = request("x", "y")

    def screen(base, f, n, root, cache):
        return dict(
            directory=str(root),
            factor=f,
            levels=n,
            slope=float(n),
            error=1 / n,
            status="screened",
            geometry="valid",
        )

    def finish(cfg, row, req):
        row.update(
            status="verified_field_and_winding",
            efficiency=float(row["levels"]),
            field={"passes": [dict(peak_error_pct=1.0, volume_r2=0.999, slope_mT_per_m_per_A=4)]},
            manufacturing=dict(
                same_layer_gap_lower_bound_mm=0.2, wire_gap_lower_bound_mm=0.2, bend_radius_mm=5
            ),
            power_per_gradient_squared=1,
        )

    molds = []
    attempts = []

    def mold(cfg, row):
        molds.append(row["directory"])
        if len(molds) == 1:
            raise RuntimeError("fixture mold failure")
        row["status"] = "mold_verified"

    def assemble(batch, configs, results):
        attempts.append([r.output_dir for r in results])
        if len(attempts) == 1:
            raise auto.AssemblyFeasibilityError("fixture terminal interference")
        return {"scene_path": "fixture.glb"}

    monkeypatch.setattr(auto, "_screen", screen)
    monkeypatch.setattr(auto, "_finalist", finish)
    monkeypatch.setattr(auto, "_mold", mold)
    monkeypatch.setattr(auto, "finalize_batch", assemble)
    report = auto.design(req, tmp_path)
    assert report["status"] == "complete"
    assert len(attempts) == 2 and attempts[0] != attempts[1]
    assert list(report["selected"].values()) == attempts[-1]
    assert report["selected"] == json.loads((tmp_path / "auto_design.json").read_text())["selected"]
    assert any(r["status"] == "mold_error" for r in report["axes"]["x"])
    with pytest.raises(FileExistsError):
        auto.design(req, tmp_path)


def test_cancel_marks_study(tmp_path):
    (tmp_path / "auto_design.json").write_text('{"status":"running","axes":{"x":[]}}')
    write_job_status(tmp_path, "cancelled", kind="auto")
    data = json.loads((tmp_path / "auto_design.json").read_text())
    assert data["status"] == "cancelled" and data["axes"] == {"x": []}


def test_exhausted_search_retains_field_near_miss(monkeypatch, tmp_path):
    def search(base, req, root, rows, record, n):
        rows.append(
            dict(
                status="field_failed", reason="Peak error 6.1%", field={"passes": [{"peak_error_pct": 6.1}]}
            )
        )
        record()
        return []

    monkeypatch.setattr(auto, "_search", search)
    report = auto.design(request("x"), tmp_path)
    assert report["status"] == "no_verified_design" and "selected" not in report
    assert "6.1%" in report["summary"]
