import numpy as np
import pytest

from halbach_coils.coilgen import field_score


def test_signed_ellipsoid_fit(monkeypatch):
    def field(path, xyz):
        return np.vstack((np.zeros_like(xyz[0]), 0.001 * (2 + 7 * xyz[2]), np.zeros_like(xyz[0])))

    monkeypatch.setattr(field_score, 'field_at_points', field)
    report = field_score.score_conductor(None, 'z', '-y', (.02, .03, .04), min_r2=.98)
    assert report['status'] == 'passed'
    first, second = report['passes']
    assert first['volume_samples'] == 2553
    assert first['peak_samples'] == 2553 + 774
    assert second['slope_mT_per_m_per_A'] == pytest.approx(-7)
    assert second['offset_mT_per_A'] == pytest.approx(-2)
    assert second['volume_r2'] == pytest.approx(1)
    assert second['peak_error_pct'] < 1e-10


def test_off_axis_boundary_distortion_distinguishes_tolerances(monkeypatch):
    def field(path, xyz):
        x, y, z = xyz
        return np.vstack((x + .1*y**8, 0*y, 0*z)) * .001

    monkeypatch.setattr(field_score, 'field_at_points', field)
    args = (None, 'x', '+x', (1, 1, 1))
    assert field_score.score_conductor(*args, min_r2=.98)['status'] == 'passed'
    result = field_score.score_conductor(*args, max_error_pct=5)
    assert result['status'] == 'failed'
    assert abs(result['passes'][-1]['worst_xyz_m'][1]) == pytest.approx(1)


def test_unstable_decision_exhausts_refinement(monkeypatch):
    factors = iter([.1, 0, .1])

    def field(path, xyz):
        x, y, z = xyz
        return np.vstack((x + next(factors)*y**2, 0*y, 0*z)) * .001

    # R² is fitted on each independent interior, including after a decision flip.
    monkeypatch.setattr(field_score, 'field_at_points', field)
    report = field_score.score_conductor(None, 'x', '+x', (1, 1, 1), min_r2=.9999)
    assert report['status'] == 'unresolved'
    assert [step['meets_threshold'] for step in report['passes']] == [False, True, False]


def test_degenerate_field(monkeypatch):
    monkeypatch.setattr(field_score, 'field_at_points', lambda path, xyz: np.ones_like(xyz))
    with pytest.raises(ValueError, match='resolvable gradient'):
        field_score.score_conductor(None, 'x', '+z', (.01, .02, .03))


@pytest.mark.parametrize('roi,kwargs', [
    ((0, 1, 1), {}), ((1, 2), {}), ((1, 1, 1), {'min_r2': np.nan}),
    ((1, 1, 1), {'max_error_pct': -1}), ((1, 1, 1), {'min_r2': .9, 'max_error_pct': 5}),
])
def test_invalid_requirements(roi, kwargs):
    with pytest.raises(ValueError):
        field_score.score_conductor(None, 'x', '+z', roi, **kwargs)
