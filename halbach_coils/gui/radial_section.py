"""Radial section shared by the Pipeline and Auto Design geometry previews."""

import math
from typing import Tuple

import numpy as np
from matplotlib.patches import Circle, Polygon


def _annular_sector_poly(r_in: float, r_out: float,
                         t0: float, t1: float, n: int = 72) -> np.ndarray:
    """Closed polygon for an annular sector (angles in radians, CCW from +x)."""
    ts_out = np.linspace(t0, t1, n)
    ts_in = np.linspace(t1, t0, n)
    x = np.concatenate([r_out * np.cos(ts_out), r_in * np.cos(ts_in)])
    y = np.concatenate([r_out * np.sin(ts_out), r_in * np.sin(ts_in)])
    return np.column_stack([x, y])

def _radial_ellipse_polys(
    center_radius: float,
    theta: float,
    semi_radial: float,
    semi_tangent: float,
    peel_toward: str,
    peel_frac: float,
    n: int = 48,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (kept, peel, outline) polygons for a radially aligned groove ellipse.

    ``peel_toward`` is ``'out'`` (toward +radial / R_ext) or ``'in'``
    (toward -radial / R_int). ``peel_frac`` is ``auto_margin_pct`` in [0, 1].
    """
    peel_frac = float(np.clip(peel_frac, 0.0, 1.0))
    rux, ruy = math.cos(theta), math.sin(theta)
    tux, tuy = -math.sin(theta), math.cos(theta)
    gx = center_radius * rux
    gy = center_radius * ruy

    def _xy(lr: float, lt: float) -> Tuple[float, float]:
        return (gx + lr * rux + lt * tux, gy + lr * ruy + lt * tuy)

    def _on_ellipse(a: float) -> Tuple[float, float]:
        return _xy(semi_radial * math.cos(a), semi_tangent * math.sin(a))

    outline = np.asarray(
        [_on_ellipse(2.0 * math.pi * i / n) for i in range(n)], dtype=float)

    # Peel depth along local radial from the free-surface tip.
    peel = 2.0 * peel_frac * semi_radial
    if peel < 1e-15 or semi_radial <= 0:
        return outline.copy(), np.empty((0, 2)), outline

    if peel_toward == 'out':
        # Peel occupies lr in (split, +semi]; split = semi - peel.
        split = semi_radial - peel
        split = float(np.clip(split, -semi_radial, semi_radial))
        a0 = math.acos(float(np.clip(split / semi_radial, -1.0, 1.0)))
        # Outer tip: a in [-a0, +a0] (cos large / outward).
        peel_poly = np.asarray(
            [_on_ellipse(a) for a in np.linspace(-a0, a0, max(n // 2, 8))],
            dtype=float)
        # Kept: complementary arc a in [a0, 2pi - a0].
        kept_poly = np.asarray(
            [_on_ellipse(a) for a in np.linspace(a0, 2.0 * math.pi - a0,
                                                 max(n, 16))],
            dtype=float)
    else:
        # Peel occupies lr in [-semi, split); split = -semi + peel.
        split = -semi_radial + peel
        split = float(np.clip(split, -semi_radial, semi_radial))
        a0 = math.acos(float(np.clip(split / semi_radial, -1.0, 1.0)))
        # Inner tip: a in [a0, 2pi - a0] (cos small / inward).
        peel_poly = np.asarray(
            [_on_ellipse(a) for a in np.linspace(a0, 2.0 * math.pi - a0,
                                                 max(n // 2, 8))],
            dtype=float)
        # Kept: complementary outer-ish arc a in [-a0, +a0].
        kept_poly = np.asarray(
            [_on_ellipse(a) for a in np.linspace(-a0, a0, max(n, 16))],
            dtype=float)

    return kept_poly, peel_poly, outline

def draw_radial_section(ax, cfg, tr):
    """Draw radial dimensions, both groove layers and the insulated cable."""
    r_outer = cfg.shell_outer_radius
    r_inner = cfg.shell_inner_radius
    design_r = cfg.cylinder_design_radius
    peel = cfg.radial_peel
    h = cfg.cable_height
    gap = cfg.layer_crossing_gap
    wall = cfg.shell_wall_thickness
    margin_pct = cfg.shell.auto_margin_pct
    shift = cfg.normal_shift_length
    inner_layer_r = design_r + shift
    semi_a = cfg.conductor_semi_a
    semi_b = cfg.conductor_semi_b
    real_cable_radius = 0.5 * cfg.wire.conductor_width

    degenerate = (r_outer <= 0 or r_inner <= 0 or design_r <= 0
                  or wall <= 0 or r_inner >= r_outer or h <= 0)
    if degenerate:
        raise ValueError("Invalid geometry")

    ax.clear()
    ax.set_aspect('equal')
    ax.axis('off')

    # Angular FOV and groove spacing lock to the physical arc lengths that
    # look good at R_ref = 0.04 m (~74° sector, grooves ~20° apart).
    # Larger R → proportionally narrower angles so wall/cables keep size.
    r_ref = 0.04
    theta_mid = math.radians(45.0)
    theta_span_ref = math.radians(74.0)   # was 8°..82°
    theta_sep_ref = math.radians(20.0)    # was 35° and 55°
    mid_r = max(0.5 * (r_inner + r_outer), 1e-6)
    arc_span_ref = r_ref * theta_span_ref
    arc_sep_ref = r_ref * theta_sep_ref
    theta_span = arc_span_ref / mid_r
    theta_sep = arc_sep_ref / mid_r
    # Only cap the upper angle (small cylinders); never inflate separation.
    theta_span = min(theta_span, math.radians(85.0))
    theta_sep = min(theta_sep, 0.55 * theta_span)
    t0 = theta_mid - 0.5 * theta_span
    t1 = theta_mid + 0.5 * theta_span
    th_outer = theta_mid - 0.5 * theta_sep
    th_inner = theta_mid + 0.5 * theta_sep

    layer_keep = max(h - peel, 0.0)  # radial thickness of each gray band

    r_outer_inner = r_outer - layer_keep          # inner edge of outer gray
    r_inner_outer = r_inner + layer_keep          # outer edge of inner gray
    # Gap band between the two gray layers (may be ~0).
    gap_hi = r_outer_inner
    gap_lo = r_inner_outer

    # --- Wall layers ---
    gray = '#c5c5c5'
    gray_edge = '#555555'
    blue_gap = '#b7dff5'
    blue_edge = '#3a7ca5'

    outer_poly = _annular_sector_poly(r_outer_inner, r_outer, t0, t1)
    ax.add_patch(Polygon(outer_poly, closed=True, facecolor=gray,
                         edgecolor=gray_edge, linewidth=1.0, zorder=1))

    if gap_hi - gap_lo > 1e-9:
        gap_poly = _annular_sector_poly(gap_lo, gap_hi, t0, t1)
        ax.add_patch(Polygon(gap_poly, closed=True, facecolor=blue_gap,
                             edgecolor=blue_edge, linewidth=0.8, zorder=1))
    elif gap > 0:
        # Degenerate thin gap: draw a mid-arc line.
        ts = np.linspace(t0, t1, 48)
        r_mid = 0.5 * (gap_lo + gap_hi)
        ax.plot(r_mid * np.cos(ts), r_mid * np.sin(ts),
                color=blue_edge, lw=1.2, zorder=2)

    inner_poly = _annular_sector_poly(r_inner, r_inner_outer, t0, t1)
    ax.add_patch(Polygon(inner_poly, closed=True, facecolor=gray,
                         edgecolor=gray_edge, linewidth=1.0, zorder=1))

    # Outer / inner bore outlines (emphasize shell faces).
    ts = np.linspace(t0, t1, 64)
    ax.plot(r_outer * np.cos(ts), r_outer * np.sin(ts),
            color='#111111', lw=1.6, zorder=3)
    ax.plot(r_inner * np.cos(ts), r_inner * np.sin(ts),
            color='#111111', lw=1.6, zorder=3)

    # --- Grooves (radially oriented ellipses, peel-split) ---
    kept_color = '#7dcf8a'
    peel_color = '#e57373'
    groove_edge = '#5a3a00'
    groove_specs = (
        (design_r, th_outer, 'out'),      # capa exterior
        (inner_layer_r, th_inner, 'in'),  # capa interior
    )
    cable_centers = []
    for center_r, th, peel_dir in groove_specs:
        if center_r <= 0:
            continue
        kept_poly, peel_poly, outline = _radial_ellipse_polys(
            center_r, th, semi_a, semi_b, peel_dir, margin_pct)
        if len(kept_poly) >= 3:
            ax.add_patch(Polygon(kept_poly, closed=True,
                                 facecolor=kept_color, edgecolor='none',
                                 alpha=0.95, zorder=4))
        if len(peel_poly) >= 3 and margin_pct > 1e-6:
            ax.add_patch(Polygon(peel_poly, closed=True,
                                 facecolor=peel_color, edgecolor='none',
                                 alpha=0.95, zorder=4))
        if len(outline) >= 3:
            ax.add_patch(Polygon(outline, closed=True,
                                 facecolor='none', edgecolor=groove_edge,
                                 linewidth=1.2, zorder=5))

        # Real cable section: electrically circular and independent from
        # the deformed ellipse used to manufacture the groove.
        cable_center = (center_r * math.cos(th), center_r * math.sin(th))
        cable_centers.append(cable_center)
        cable_fits = real_cable_radius <= min(semi_a, semi_b) + 1e-12
        ax.add_patch(Circle(
            cable_center,
            radius=real_cable_radius,
            facecolor='#d99058',
            edgecolor='#6d3217' if cable_fits else '#b71c1c',
            linewidth=1.25,
            alpha=0.82,
            zorder=5.5,
        ))
        bare = cfg.wire.bare_diameter_m
        if bare is not None and 0 < bare / 2 < real_cable_radius:
            ax.add_patch(Circle(cable_center, radius=bare / 2, facecolor='#ac602e',
                                edgecolor='none', zorder=5.6))

    # --- Zoom on geometry only; labels use axes-fraction (never clipped) ---
    def _pt(r, th):
        return r * math.cos(th), r * math.sin(th)

    geom_pad = max(0.18 * wall, 2.5 * semi_a, 1e-4)
    pts = []
    for r in (r_inner, r_outer):
        for th in (t0, t1, theta_mid):
            pts.append(_pt(r, th))
    for center_r, th, _ in groove_specs:
        if center_r > 0:
            pts.append(_pt(center_r + semi_a, th))
            pts.append(_pt(max(center_r - semi_a, 0.0), th))
            pts.append((
                center_r * math.cos(th) - semi_b * math.sin(th),
                center_r * math.sin(th) + semi_b * math.cos(th),
            ))
            pts.append((
                center_r * math.cos(th) + semi_b * math.sin(th),
                center_r * math.sin(th) - semi_b * math.cos(th),
            ))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs) - geom_pad, max(xs) + geom_pad
    y0, y1 = min(ys) - geom_pad, max(ys) + geom_pad
    # Extra room on left/bottom/right for the floating labels' arrows.
    span = max(x1 - x0, y1 - y0, arc_span_ref * 0.75)
    mid_r_pt = _pt(mid_r, theta_mid)
    # Bias center slightly so shell sits mid-right; labels occupy margins.
    cxv = mid_r_pt[0] + 0.02 * span
    cyv = mid_r_pt[1] + 0.02 * span
    ax.set_xlim(cxv - 0.55 * span, cxv + 0.45 * span)
    ax.set_ylim(cyv - 0.52 * span, cyv + 0.48 * span)

    spoke = t0 + 0.10 * theta_span
    p_ext = _pt(r_outer, spoke)
    p_int = _pt(r_inner, spoke)
    r_gap = 0.5 * (gap_lo + gap_hi) if (gap_hi - gap_lo) > 1e-12 else mid_r
    p_gap = _pt(r_gap, theta_mid)
    th_wall = t1 - 0.12 * theta_span
    p_w0 = _pt(r_inner, th_wall)
    p_w1 = _pt(r_outer, th_wall)
    mid_w = (0.5 * (p_w0[0] + p_w1[0]), 0.5 * (p_w0[1] + p_w1[1]))
    r_peel_pt = design_r + max(semi_a - 0.5 * peel, 0.25 * semi_a)
    p_peel = _pt(r_peel_pt, th_outer)

    arrow = dict(arrowstyle='->', lw=0.8, shrinkA=0, shrinkB=2)
    # Labels in axes fraction → always inside the plot frame.
    ax.annotate(
        f"$R_{{int}}$ = {r_inner*1000:.1f} mm",
        xy=p_int, xycoords='data',
        xytext=(0.04, 0.44), textcoords='axes fraction',
        fontsize=7.5, color='#111111', ha='left', va='center',
        arrowprops=dict(color='#111111', **arrow),
        zorder=6, clip_on=False,
    )
    ax.annotate(
        f"$R_{{ext}}$ = {r_outer*1000:.1f} mm",
        xy=p_ext, xycoords='data',
        xytext=(0.04, 0.30), textcoords='axes fraction',
        fontsize=7.5, color='#111111', ha='left', va='center',
        arrowprops=dict(color='#111111', **arrow),
        zorder=6, clip_on=False,
    )
    ax.annotate(
        tr("Gap: {value:.2f} mm", value=gap*1000),
        xy=p_gap, xycoords='data',
        xytext=(0.55, 0.90), textcoords='axes fraction',
        fontsize=7.5, color='#1a5f7a', ha='center', va='top',
        arrowprops=dict(color='#1a5f7a', **arrow),
        zorder=6, clip_on=False,
    )
    ax.annotate(
        tr("Thickness: {value:.2f} mm", value=wall * 1000),
        xy=mid_w, xycoords='data',
        xytext=(0.22, 0.90), textcoords='axes fraction',
        fontsize=7.5, color='#333333', ha='center', va='top',
        arrowprops=dict(color='#333333', **arrow),
        zorder=6, clip_on=False,
    )
    ax.annotate(
        tr("Trim: {value:.0f}%", value=margin_pct * 100),
        xy=p_peel, xycoords='data',
        xytext=(0.90, 0.70), textcoords='axes fraction',
        fontsize=7.5, color='#b71c1c', ha='right', va='center',
        arrowprops=dict(color='#b71c1c', **arrow),
        zorder=6, clip_on=False,
    )
    if cable_centers:
        ax.text(
            0.95, 0.18,
            tr(
                "● Cable Ø {value:.2f} mm",
                value=2.0 * real_cable_radius * 1000.0,
            ),
            fontsize=7.5, color='#6d3217', ha='right', va='center',
            transform=ax.transAxes, zorder=7, clip_on=False,
        )
    ax.annotate(
        '', xy=p_w1, xytext=p_w0,
        arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.9),
        zorder=6,
    )
