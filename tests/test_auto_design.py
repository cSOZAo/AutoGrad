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
    advisory = manufacturing_report(cfg, BuildProfile(0.1, 0, 0.1, 1), path, rings, advisory_web=True)
    assert advisory["advisories"] and not advisory["passed"]
    assert any("Wire gap" in s for s in advisory["problems"])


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
    report = auto.design(req, tmp_path, max_trials=5)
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
        n["evaluated"] += 1
        rows.append(
            dict(
                status="field_failed", reason="Peak error 6.1%", field={"passes": [{"peak_error_pct": 6.1}]}
            )
        )
        record()
        yield []

    monkeypatch.setattr(auto, "_search", search)
    report = auto.design(request("x"), tmp_path, max_trials=1)
    assert report["status"] == "no_verified_design" and "selected" not in report
    assert "6.1%" in report["summary"]


def test_gz_size_and_feedback_drive_search():
    from itertools import islice

    req = auto.Request([auto.Layer("z", 143, 435, (125,) * 3)], 446.5, 2, 1.8, 7.8, 3.2)
    cfg = req.configurations()[1][0]
    board = []
    trials = auto._proposals(cfg, req, board)
    seeds = list(islice(trials, 3))
    assert [n for f, n, route in seeds] == [28, 24, 32]
    for (f, n, route), error in zip(seeds, [11, 16, 21]):
        board.append(
            dict(
                levels=n,
                factor=f,
                alternative_routing=route,
                status="field_failed",
                field={"passes": [dict(peak_error_pct=error)]},
            )
        )
    assert next(trials)[:2] == (100, 30)
    factor, levels, _ = next(trials)
    assert 30 < factor < 500 and factor != 100 and levels == 28
    samples = list(islice(trials, 100))
    assert len(set(samples)) == 100
    assert (100, 28, "offset_low") in samples
    assert (100, 28, "offset_high") in samples
    assert sum(n >= 20 for _, n, _ in samples) > 85
    assert (
        auto.Request.from_dict(dict(asdict(req), profile={"bend_radius_mm": 3})).profile.bend_radius_mm == 1
    )


def test_continues_until_finish_and_retains_five(monkeypatch, tmp_path):
    def screen(base, f, n, folder, cache):
        folder.mkdir(parents=True)
        (folder / "trial").write_text("test")
        return dict(status="screened", slope=n, error=1)

    def finish(cfg, row, req):
        index = int(Path(row["directory"]).name.split("-")[-1])
        score = dict(peak_error_pct=5 + 100 / index, volume_r2=0.99, slope_mT_per_m_per_A=1)
        row.update(status="field_failed", field={"passes": [score]}, reason="Outside tolerance")

    def progress(axis, count, event, leaders):
        assert len(leaders) == min(count, 5)
        assert len(list((tmp_path / "GX").iterdir())) == min(count, 5)
        if count == 42:
            (tmp_path / ".finish").touch()

    monkeypatch.setattr(auto, "_screen", screen)
    monkeypatch.setattr(auto, "_finalist", finish)
    report = auto.design(request("x"), tmp_path, on_progress=progress)
    assert report["stats"]["x"]["evaluated"] == 42
    assert report["stats"]["x"]["outcomes"] == {"field_failed": 42}
    assert [Path(r["directory"]).name for r in report["axes"]["x"]] == [
        f"candidate-{i:06}" for i in range(42, 37, -1)
    ]
    assert report["status"] == "no_verified_design"
    with pytest.raises(ValueError):
        auto._discard(tmp_path / "candidate-000001", tmp_path / "GX")


def test_only_negligible_carving_debris_is_removed():
    import manifold3d as m
    from halbach_coils.coilgen.shell import remove_carving_debris

    carrier = m.Manifold.cube((0.05, 0.05, 0.05))
    chip = m.Manifold.cube((0.00005,) * 3).translate((0.1, 0, 0))
    assert len(remove_carving_debris(carrier + chip).decompose()) == 1
    assert len(remove_carving_debris(carrier + carrier.translate((0.1, 0, 0))).decompose()) == 2


def test_cancel_discards_only_the_active_trial(tmp_path):
    root = tmp_path / "GZ"
    kept = root / "candidate-000005"
    staging = root / "candidate-000006"
    kept.mkdir(parents=True)
    staging.mkdir()
    manifest = tmp_path / "auto_design.json"
    auto._save(manifest, dict(status="running", stats={"z": {"working": staging.name}}))
    write_job_status(tmp_path, "cancelled", kind="auto")
    assert kept.exists() and not staging.exists()
    assert "working" not in json.loads(manifest.read_text())["stats"]["z"]


def test_verified_winding_outweighs_stronger_failed_mold():
    def row(index, passed):
        return dict(
            status="mold_verified" if passed else "mold_rejected",
            directory=str(index),
            efficiency=index,
            manufacturing={"same_layer_gap_lower_bound_mm": 0.2},
            field={"passes": [dict(peak_error_pct=1, slope_mT_per_m_per_A=index)]},
            power_per_gradient_squared=1,
        )

    pool = [row(i, True) for i in range(1, 8)] + [row(100, False)]
    assert [r["efficiency"] for r in auto._shortlist(pool, request("x"))] == [7, 6, 5, 4, 3]
