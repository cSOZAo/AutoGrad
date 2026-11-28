import numpy as np
import trimesh

from halbach_coils.coilgen import auto_bench


def test_coupon_retains_original_mm_size(tmp_path):
    mesh = trimesh.creation.box(extents=[40, 4, 90])
    mold = tmp_path / "mold.stl"
    mesh.export(mold)
    coupons = auto_bench.coupons(
        mold,
        np.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.045], [0.0, 0.0, 0.01]]),
        {"turn_xyz_m": [0, 0, 0]},
        tmp_path / "samples",
    )
    assert len(coupons) == 2
    np.testing.assert_allclose(trimesh.load_mesh(coupons[1]).extents, [30, 4, 30], atol=0.01)


def test_paired_current_survey_recovers_signed_efficiency(tmp_path, monkeypatch):
    filename = tmp_path / "map.csv"
    filename.write_text("x_mm,y_mm,z_mm,b_plus_mT,b_minus_mT\n-10,0,0,9.96,10.04\n10,0,0,10.04,9.96\n")

    def model(path, coords):
        x, y, z = coords
        return np.vstack((0 * x, -0.002 * x, 0 * z))

    monkeypatch.setattr(auto_bench, "field_at_points", model)
    result = auto_bench.compare(None, "x", "-y", filename, 2.0, 0.01)
    assert abs(result["measured_slope_mT_per_m_per_A"] - 2) < 1e-9
    assert result["peak_difference_mT_per_A"] < 1e-12
    assert result["measured_sample_r2"] == 1
    assert result["measured_peak_error_pct"] < 1e-9
