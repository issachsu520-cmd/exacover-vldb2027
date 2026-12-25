"""Generate publication-grade vector PDFs for Fig 1 (3D Zoomed Architecture) and Fig 2 (Real China Data & Local Parity)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import (
    Circle,
    ConnectionPatch,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon as MplPolygon,
    Rectangle,
)
import numpy as np
import pyarrow.parquet as pq
import shapely

# Cohesive low-saturation academic editorial palette
C_NAVY = "#224B75"
C_NAVY_DARK = "#16324F"
C_NAVY_MID = "#36628D"
C_NAVY_LIGHT = "#DCE6F0"
C_NAVY_BG = "#F3F6FA"

C_STEEL = "#4F79A1"
C_STEEL_DARK = "#335473"
C_STEEL_LIGHT = "#D6E3EF"
C_STEEL_BG = "#F2F6FA"

C_SAGE = "#3B7A71"
C_SAGE_DARK = "#26544D"
C_SAGE_LIGHT = "#D4E8E4"
C_SAGE_BG = "#F1F7F6"

C_TERRA = "#B36449"
C_TERRA_DARK = "#82422C"
C_TERRA_LIGHT = "#EFDDD6"
C_TERRA_BG = "#FAF4F1"

C_OCHRE = "#B89352"
C_OCHRE_DARK = "#7F6230"

C_PLUM = "#6A617D"
C_PLUM_DARK = "#494259"
C_PLUM_LIGHT = "#E2DFE8"
C_PLUM_BG = "#F5F4F8"

C_SLATE = "#334155"
C_DARK = "#1E293B"
C_MUTED = "#64748B"
C_SHADOW = "#CBD5E1"
C_BORDER = "#94A3B8"
C_CANVAS = "#F7F9FB"


def _apply_tnr_rcparams() -> None:
    """Configure Windows Times New Roman with STIX mathtext fallback and Type 42 PDF embedding."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "mathtext.cal": "STIXGeneral:italic",
        "mathtext.fallback": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _shadow_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str | None = None,
    body_lines: list[str] | None = None,
    fc: str = "#FFFFFF",
    ec: str = C_NAVY,
    title_fc: str = C_NAVY,
    title_color: str = "white",
    lw: float = 1.0,
    header_h: float = 0.42,
    fs_t: float = 9.0,
    fs_b: float = 8.2,
    zorder: float = 3.0,
    body_y_frac: float = 0.50,
    ha_body: str = "center",
    shadow: bool = True,
    rounding: float = 0.08,
) -> None:
    """Draw a softly shadowed rounded card with an optional dark ribbon header."""
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.06, y - 0.07),
            w,
            h,
            boxstyle=f"round,pad=0.015,rounding_size={rounding}",
            facecolor=C_SHADOW,
            edgecolor="none",
            alpha=0.55,
            zorder=max(zorder - 0.6, 0.5),
        ))
    ax.add_patch(FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.015,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    ))
    if title:
        ax.add_patch(FancyBboxPatch(
            (x, y + h - header_h),
            w,
            header_h,
            boxstyle=f"round,pad=0.015,rounding_size={min(rounding, 0.07)}",
            facecolor=title_fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=zorder + 0.2,
        ))
        # Subtle top bevel highlight inside ribbon
        ax.plot(
            [x + 0.08, x + w - 0.08],
            [y + h - 0.03, y + h - 0.03],
            color="white",
            alpha=0.28,
            lw=0.8,
            zorder=zorder + 0.3,
        )
        ax.text(
            x + w * 0.5,
            y + h - header_h * 0.5,
            title,
            ha="center",
            va="center",
            fontsize=fs_t,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 0.4,
        )
    if body_lines:
        avail_h = h - (header_h if title else 0.0)
        bx = x + (w * 0.5 if ha_body == "center" else 0.14)
        ax.text(
            bx,
            y + avail_h * body_y_frac,
            "\n".join(body_lines),
            ha=ha_body,
            va="center",
            fontsize=fs_b,
            color=C_DARK,
            linespacing=1.24,
            zorder=zorder + 0.4,
        )


def _iso_slab(
    ax,
    x: float,
    y: float,
    w: float,
    dx: float,
    dy: float,
    hz: float,
    top_fc: str,
    front_fc: str,
    side_fc: str,
    ec: str = C_NAVY_DARK,
    lw: float = 0.70,
    zorder: float = 4.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Draw a 3D extruded parallelepiped and return its top-face 4 corners."""
    front = [(x, y), (x + w, y), (x + w, y + hz), (x, y + hz)]
    top = [(x, y + hz), (x + w, y + hz), (x + w + dx, y + hz + dy), (x + dx, y + hz + dy)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + hz + dy), (x + w, y + hz)]
    ax.add_patch(MplPolygon(front, closed=True, facecolor=front_fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=zorder))
    ax.add_patch(MplPolygon(side, closed=True, facecolor=side_fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=zorder))
    ax.add_patch(MplPolygon(top, closed=True, facecolor=top_fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=zorder + 0.05))
    return top[0], top[1], top[2], top[3]


def _bevel_bar(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    hi_fc: str = "white",
    ec: str = "white",
    lw: float = 0.65,
    zorder: float = 4.0,
    rounding: float = 0.05,
) -> None:
    """Draw a subtly shadowed bar with a top inner bevel highlight."""
    ax.add_patch(FancyBboxPatch(
        (x + 0.035, y - 0.040), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rounding}",
        facecolor=C_SHADOW, edgecolor="none", alpha=0.55, zorder=zorder - 0.2,
    ))
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))
    ax.add_patch(Rectangle(
        (x + 0.04, y + h - min(0.08, h * 0.22)),
        max(w - 0.08, 0.05),
        min(0.06, h * 0.16),
        facecolor=hi_fc, edgecolor="none", alpha=0.22, zorder=zorder + 0.1,
    ))


def _hilbert_norm(order: int) -> np.ndarray:
    """Generate an Order-n Hilbert curve normalized into [0, 1]^2."""
    n = 1 << order
    pts = []
    for d in range(n * n):
        t = d
        x = y = 0
        s = 1
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            x += s * rx
            y += s * ry
            t //= 4
            s *= 2
        pts.append(((x + 0.5) / n, (y + 0.5) / n))
    return np.asarray(pts, dtype=np.float64)


def _rot_norm(pts: np.ndarray, ori: int) -> np.ndarray:
    """Rotate normalized [0,1]^2 curve by quadrant orientation 0..3."""
    p = pts - 0.5
    if ori % 4 == 1:
        p = np.column_stack([-p[:, 1], p[:, 0]])
    elif ori % 4 == 2:
        p = np.column_stack([-p[:, 0], -p[:, 1]])
    elif ori % 4 == 3:
        p = np.column_stack([p[:, 1], -p[:, 0]])
    return p + 0.5


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_SLATE,
    lw: float = 1.4,
    rad: float = 0.0,
    label: str | None = None,
    lx: float | None = None,
    ly: float | None = None,
    fs: float = 8.0,
    ls: str = "-",
    zorder: float = 7.5,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=11.0,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        tx = 0.5 * (x0 + x1) if lx is None else lx
        ty = 0.5 * (y0 + y1) + 0.22 if ly is None else ly
        ax.text(
            tx,
            ty,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, lw=0.65, alpha=0.96),
            zorder=zorder + 0.5,
        )


def _glyph_badge(ax, x: float, y: float, sym: str, color: str, radius: float = 0.17, fs: float = 8.8, zorder: float = 8.5) -> None:
    ax.add_patch(Circle((x + 0.025, y - 0.028), radius, facecolor=C_SHADOW, edgecolor="none", alpha=0.6, zorder=zorder - 0.1))
    ax.add_patch(Circle((x, y), radius, facecolor="white", edgecolor=color, linewidth=1.25, zorder=zorder))
    ax.text(x, y, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=color, zorder=zorder + 0.1)


def draw_architecture(out_pdf: Path, preview_png: Path | None = None) -> None:
    _apply_tnr_rcparams()
    fig, ax = plt.subplots(figsize=(13.6, 7.15))
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(0.0, 10.85)
    ax.axis("off")

    # =========================================================================
    # Top Banner: Section (a) Title + Elevated Operator Legend Bar
    # =========================================================================
    ax.text(
        0.18, 10.50, "(a) End-to-End ExaCover Architecture",
        ha="left", va="center", fontsize=12.4, fontweight="bold", color=C_DARK, zorder=6,
    )
    _shadow_box(
        ax, 6.75, 10.22, 13.07, 0.54,
        fc=C_CANVAS, ec=C_BORDER, lw=0.85, shadow=True, rounding=0.09, zorder=2.0,
    )
    legend_items = [
        (7.16, r"$\oplus$", C_TERRA_DARK, "XOR Parity"),
        (9.52, r"$\ominus$", C_SAGE_DARK, "Prefix Delta"),
        (12.02, r"$\wedge$", C_TERRA, "2D Det. (--fmad=false)"),
        (15.65, "‖", C_PLUM_DARK, "DMA / Co-Run"),
        (18.18, "H", C_STEEL_DARK, "Klein-4 Step"),
    ]
    for lx, lsym, lcol, ltxt in legend_items:
        _glyph_badge(ax, lx, 10.49, lsym, lcol, radius=0.165, fs=8.8, zorder=8.0)
        ax.text(lx + 0.24, 10.49, ltxt, ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_DARK, zorder=8.2)

    # =========================================================================
    # Top Row Stage Containers (y = 5.52 .. 10.06)
    # =========================================================================
    stages = [
        (0.18, 5.52, 4.50, 4.54, "1. Offline Layout & Calibration (§3)", C_NAVY_BG, C_NAVY),
        (5.12, 5.52, 4.98, 4.54, "2. GPU/Host Covering & Router (§4)", C_STEEL_BG, C_STEEL_DARK),
        (10.54, 5.52, 4.98, 4.54, "3. Dual-Path Exact Eval (§5.1–5.2)", C_SAGE_BG, C_SAGE_DARK),
        (15.96, 5.52, 3.86, 4.54, "4. VRAM & Hybrid (§5.3)", C_PLUM_BG, C_PLUM_DARK),
    ]
    for sx, sy, sw, sh, stitle, sfc, sec in stages:
        ax.add_patch(FancyBboxPatch(
            (sx + 0.06, sy - 0.07), sw, sh,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=C_SHADOW, edgecolor="none", alpha=0.40, zorder=0.8,
        ))
        ax.add_patch(FancyBboxPatch(
            (sx, sy), sw, sh,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor=sfc, edgecolor=sec, linewidth=1.1, linestyle="--", zorder=1.2,
        ))
        _bevel_bar(ax, sx + 0.06, sy + sh - 0.44, sw - 0.12, 0.38, fc=sec, ec="none", zorder=2.2, rounding=0.07)
        ax.text(sx + sw * 0.5, sy + sh - 0.25, stitle, ha="center", va="center", fontsize=9.4, fontweight="bold", color="white", zorder=2.6)

    # -------------------------------------------------------------------------
    # Stage 1: 3D Stacked Hilbert Shards + Columnar Mmap Cubes + 3D Cost Chart
    # -------------------------------------------------------------------------
    _shadow_box(
        ax, 0.32, 7.16, 4.22, 2.34,
        "Hilbert Shards & Prefix Arrays",
        fc="#FFFFFF", ec=C_NAVY, title_fc=C_NAVY, header_h=0.38, fs_t=8.9, zorder=3.0,
    )
    # Left side: 3 stacked 3D isometric shard slabs with live Order-2 Hilbert curve on top face
    h2 = _hilbert_norm(2)
    slab_specs = [
        (0.42, 7.98, C_NAVY_LIGHT, C_STEEL_LIGHT, "#B9CADB", 3.6),
        (0.42, 8.20, "#E7EFF6", C_NAVY_LIGHT, C_STEEL_LIGHT, 4.0),
        (0.42, 8.42, "#F4F8FC", C_STEEL, C_NAVY, 4.4),
    ]
    top_quad = None
    for idx_s, (slx, sly, tfc, ffc, sfc, zo) in enumerate(slab_specs):
        q = _iso_slab(ax, slx, sly, 1.36, 0.38, 0.32, 0.15, tfc, ffc, sfc, ec=C_NAVY_DARK, lw=0.72, zorder=zo)
        if idx_s == 2:
            top_quad = q
    if top_quad is not None:
        x0_t, y0_t = top_quad[0]
        w_t = 1.36
        dx_t, dy_t = 0.38, 0.32
        u = 0.10 + 0.80 * h2[:, 0]
        v = 0.10 + 0.80 * h2[:, 1]
        hx = x0_t + u * w_t + v * dx_t
        hy = y0_t + v * dy_t
        ax.plot(hx, hy, color=C_NAVY_DARK, lw=1.15, solid_capstyle="round", zorder=4.8)
    ax.text(1.28, 7.79, r"Shards $p \in P_{\mathrm{act}}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY_DARK, zorder=5.0)

    # Right side: 3 extruded 3D columnar mmap blocks (generous w=1.94 for crisp interior text padding)
    for ci, (cy_m, c_txt, t_col, f_col, s_col) in enumerate([
        (8.70, "keys.mmap (uint64)", C_STEEL_LIGHT, C_STEEL, C_STEEL_DARK),
        (8.26, "x, y coords (float64)", C_NAVY_LIGHT, C_NAVY_MID, C_NAVY_DARK),
        (7.82, "P_a, P_a² (< 2^62)", C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK),
    ]):
        _iso_slab(ax, 2.38, cy_m, 1.94, 0.14, 0.10, 0.26, t_col, f_col, s_col, ec=C_DARK, lw=0.65, zorder=4.2)
        ax.text(3.35, cy_m + 0.13, c_txt, ha="center", va="center", fontsize=7.3, fontweight="bold", color="white", zorder=4.5)

    # Fence index bar at bottom of Stage 1 top card
    _bevel_bar(ax, 0.44, 7.25, 3.98, 0.39, fc=C_NAVY_BG, ec=C_NAVY, lw=0.75, zorder=4.2, rounding=0.05)
    for tk in np.linspace(0.58, 4.28, 15):
        ax.plot([tk, tk], [7.25, 7.33], color=C_NAVY, lw=0.90, zorder=4.5)
    ax.text(2.43, 7.49, "In-RAM Fence F_p (S = 1024)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_NAVY_DARK, zorder=4.6)

    # Stage 1 lower card: Cost Calibrator with mini 3D hardware bars
    _shadow_box(
        ax, 0.32, 5.66, 4.22, 1.34,
        "Paired-Median Cost Calibrator",
        fc="#FFFFFF", ec=C_NAVY_MID, title_fc=C_NAVY_MID, header_h=0.36, fs_t=8.8, zorder=3.0,
    )
    # Mini 3D twin-bar FP64 hardware comparison
    _iso_slab(ax, 0.50, 5.88, 0.36, 0.11, 0.07, 0.52, C_NAVY_LIGHT, C_NAVY, C_NAVY_DARK, ec=C_NAVY_DARK, lw=0.65, zorder=4.2)
    _iso_slab(ax, 1.06, 5.88, 0.36, 0.11, 0.07, 0.18, C_TERRA_LIGHT, C_TERRA, C_TERRA_DARK, ec=C_TERRA_DARK, lw=0.65, zorder=4.2)
    ax.text(0.68, 5.77, "A100", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_NAVY_DARK, zorder=4.5)
    ax.text(1.24, 5.77, "5070Ti", ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_TERRA_DARK, zorder=4.5)
    ax.text(1.06, 6.53, "15.8× FP64", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=4.5)
    ax.text(
        3.08, 6.13,
        "A/B interleaved micros\nOutputs (c_int, c_split,\nc_cell, c_pip, c_cpu)",
        ha="center", va="center", fontsize=8.0, color=C_DARK, linespacing=1.22, zorder=4.5,
    )

    # -------------------------------------------------------------------------
    # Stage 2: 3D Isometric Adaptive Quadtree + Mini Bellman DP Pruning Tree
    # -------------------------------------------------------------------------
    _shadow_box(
        ax, 5.26, 7.16, 4.70, 2.34,
        "ExaDirTree GPU Cover / OOC DP",
        fc="#FFFFFF", ec=C_STEEL_DARK, title_fc=C_STEEL_DARK, header_h=0.38, fs_t=8.9, zorder=3.0,
    )
    # Left half: 3D Isometric Quadtree domain base + extruded 3D Sage interior & Terracotta boundary blocks
    base_q = _iso_slab(ax, 5.46, 7.56, 1.62, 0.44, 0.56, 0.12, "#F8FAFC", "#DCE4ED", "#C2CEDC", ec=C_SLATE, lw=0.75, zorder=3.8)
    qx0, qy0 = base_q[0]
    qw, qdx, qdy = 1.62, 0.44, 0.56

    def _proj_q(u: float, v: float) -> tuple[float, float]:
        return qx0 + u * qw + v * qdx, qy0 + v * qdy

    # Grid lines on quadtree top surface
    for g in (0.25, 0.5, 0.75):
        p0, p1 = _proj_q(g, 0.0), _proj_q(g, 1.0)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#CBD5E1", lw=0.55, zorder=3.95)
        p0, p1 = _proj_q(0.0, g), _proj_q(1.0, g)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#CBD5E1", lw=0.55, zorder=3.95)

    # Raised 3D interior Sage prisms + boundary Terracotta prisms ordered back-to-front (decreasing v)
    prisms = [
        (0.25, 0.50, 0.25, 0.25, 0.20, C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK),
        (0.50, 0.50, 0.25, 0.25, 0.20, C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK),
        (0.75, 0.625, 0.125, 0.125, 0.15, C_TERRA_LIGHT, C_TERRA, C_TERRA_DARK),
        (0.25, 0.25, 0.25, 0.25, 0.20, C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK),
        (0.50, 0.25, 0.25, 0.25, 0.20, C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK),
        (0.00, 0.25, 0.25, 0.25, 0.13, "#EAD6BA", C_OCHRE, C_OCHRE_DARK),
        (0.75, 0.375, 0.125, 0.125, 0.15, C_TERRA_LIGHT, C_TERRA, C_TERRA_DARK),
        (0.75, 0.25, 0.125, 0.125, 0.15, C_TERRA_LIGHT, C_TERRA, C_TERRA_DARK),
    ]
    for u0, v0, uw, vh, phz, tfc, ffc, sfc in prisms:
        bx, by = _proj_q(u0, v0)
        _iso_slab(ax, bx, by, uw * qw, vh * qdx, vh * qdy, phz, tfc, ffc, sfc, ec=C_DARK, lw=0.55, zorder=4.2)

    poly_uv = [(0.12, 0.28), (0.55, 0.16), (0.86, 0.40), (0.76, 0.85), (0.28, 0.78)]
    poly_xy = [_proj_q(u, v) for u, v in poly_uv]
    ax.add_patch(MplPolygon(poly_xy, closed=True, facecolor="none", edgecolor=C_NAVY_DARK, lw=1.25, zorder=4.6))
    ax.text(6.48, 7.36, "Cost-Based Router", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_STEEL_DARK, zorder=4.8)

    # Right half: Bellman DP Decision Tree + H badge
    tx_r, ty_r = 8.70, 8.78
    ax.add_patch(Circle((tx_r, ty_r), 0.14, facecolor=C_STEEL, edgecolor=C_DARK, lw=0.8, zorder=4.4))
    ax.text(tx_r, ty_r, "c", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4.6)
    ch_nodes = [(7.98, 8.20, C_SAGE, True), (8.46, 8.20, C_SAGE, True), (8.94, 8.20, C_TERRA, True), (9.42, 8.20, "#E2E8F0", False)]
    for cx_n, cy_n, c_col, kept in ch_nodes:
        ax.plot([tx_r, cx_n], [ty_r - 0.12, cy_n + 0.12], color=C_SLATE if kept else C_MUTED, lw=1.0 if kept else 0.8, ls="-" if kept else ":", zorder=4.2)
        ax.add_patch(Circle((cx_n, cy_n), 0.11, facecolor=c_col, edgecolor=C_DARK if kept else C_MUTED, lw=0.75, zorder=4.4))
        if not kept:
            ax.plot([cx_n - 0.08, cx_n + 0.08], [cy_n - 0.08, cy_n + 0.08], color=C_TERRA_DARK, lw=1.4, zorder=4.6)
            ax.plot([cx_n - 0.08, cx_n + 0.08], [cy_n + 0.08, cy_n - 0.08], color=C_TERRA_DARK, lw=1.4, zorder=4.6)
    ax.text(
        8.80, 7.62,
        "Resident: GPU ExaDirTree\nOOC: Bellman DP + H2D\nZero host-DP bottleneck",
        ha="center", va="center", fontsize=7.2, color=C_DARK, linespacing=1.22, zorder=4.6,
    )
    _glyph_badge(ax, 9.65, 8.80, "H", C_STEEL_DARK, radius=0.155, fs=8.4, zorder=5.0)

    # Stage 2 lower cards: Interior Runs + Boundary Cells with mini vector visuals
    _shadow_box(
        ax, 5.26, 5.66, 2.26, 1.34,
        "Interior Runs",
        fc=C_SAGE_BG, ec=C_SAGE, title_fc=C_SAGE, header_h=0.35, fs_t=8.8, zorder=3.0,
    )
    _bevel_bar(ax, 5.44, 6.24, 0.56, 0.24, fc=C_SAGE, ec=C_SAGE_DARK, lw=0.6, zorder=4.2)
    _bevel_bar(ax, 6.08, 6.24, 0.72, 0.24, fc=C_SAGE, ec=C_SAGE_DARK, lw=0.6, zorder=4.2)
    _bevel_bar(ax, 6.88, 6.24, 0.44, 0.24, fc=C_SAGE, ec=C_SAGE_DARK, lw=0.6, zorder=4.2)
    ax.text(6.39, 5.90, "Coalesced [lo, hi)\nO(1) · Zero PIP", ha="center", va="center", fontsize=7.9, color=C_DARK, linespacing=1.18, zorder=4.4)

    _shadow_box(
        ax, 7.70, 5.66, 2.26, 1.34,
        "Boundary Cells",
        fc=C_TERRA_BG, ec=C_TERRA, title_fc=C_TERRA, header_h=0.35, fs_t=8.8, zorder=3.0,
    )
    ax.add_patch(Rectangle((7.86, 6.14), 0.42, 0.42, facecolor="#FFFDFB", edgecolor=C_TERRA, lw=1.0, zorder=4.2))
    ax.plot([7.86, 8.12, 8.28], [6.36, 6.38, 6.56], color=C_NAVY, lw=1.35, zorder=4.4)
    ax.scatter([7.98], [6.46], s=14, color=C_SAGE, zorder=4.5)
    ax.text(9.08, 6.14, "Clipped edges E_c\nAdaptive ref r_c\nMinimal leaves", ha="center", va="center", fontsize=7.8, color=C_DARK, linespacing=1.18, zorder=4.4)

    # -------------------------------------------------------------------------
    # Stage 3: 3D Extruded Prefix Array + Shared-CSR Tile Cube
    # -------------------------------------------------------------------------
    _shadow_box(
        ax, 10.68, 7.16, 4.70, 2.34,
        "O(1) Interior Prefix Subtraction",
        fc=C_SAGE_BG, ec=C_SAGE_DARK, title_fc=C_SAGE_DARK, header_h=0.38, fs_t=8.9, zorder=3.0,
    )
    # 8-block 3D extruded prefix sum array
    arr_x0, arr_y0, blk_w = 10.90, 8.32, 0.50
    for bi in range(8):
        in_rng = 2 <= bi <= 5
        tfc = C_SAGE_LIGHT if in_rng else "#E2E8F0"
        ffc = C_SAGE if in_rng else "#CBD5E1"
        sfc = C_SAGE_DARK if in_rng else C_MUTED
        _iso_slab(ax, arr_x0 + bi * blk_w, arr_y0, blk_w - 0.03, 0.14, 0.10, 0.30, tfc, ffc, sfc, ec=C_DARK, lw=0.60, zorder=4.2)
    ax.text(arr_x0 + 2 * blk_w, arr_y0 - 0.16, "p0", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_SAGE_DARK, zorder=4.5)
    ax.text(arr_x0 + 6 * blk_w, arr_y0 - 0.16, "p1", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_SAGE_DARK, zorder=4.5)
    ax.text(12.82, 7.62, "Prefix-Derived Vals (45.5% less VRAM)\nΔ = P_a[p1] − P_a[p0]  (0 point scans)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=C_DARK, linespacing=1.22, zorder=4.5)
    _glyph_badge(ax, 15.05, 8.78, r"$\ominus$", C_SAGE_DARK, radius=0.155, fs=8.8, zorder=5.0)

    _shadow_box(
        ax, 10.68, 5.66, 4.70, 1.34,
        "Shared-CSR Local Parity Kernel",
        fc=C_TERRA_BG, ec=C_TERRA, title_fc=C_TERRA, header_h=0.35, fs_t=8.8, zorder=3.0,
    )
    # Mini 3D tile slab on right of card + CSR text on left
    _iso_slab(ax, 13.78, 5.86, 0.88, 0.22, 0.14, 0.44, C_NAVY_LIGHT, C_STEEL, C_NAVY_DARK, ec=C_DARK, lw=0.65, zorder=4.2)
    ax.text(14.22, 6.08, "128-th\nTile", ha="center", va="center", fontsize=7.3, fontweight="bold", color="white", zorder=4.5)
    ax.text(
        12.24, 6.14,
        r"Dedup cells → cell_to_poly CSR" + "\n" + r"r_in $\oplus$ cross(r_c→p, E_c) + atomic",
        ha="center", va="center", fontsize=8.0, color=C_DARK, linespacing=1.25, zorder=4.5,
    )
    _glyph_badge(ax, 15.10, 6.32, r"$\oplus$", C_TERRA_DARK, radius=0.145, fs=8.2, zorder=5.0)
    _glyph_badge(ax, 15.10, 5.88, r"$\wedge$", C_TERRA, radius=0.145, fs=8.2, zorder=5.0)

    # -------------------------------------------------------------------------
    # Stage 4: 3D HBM Memory Die Stack + Admission Gate + Hybrid Split Bar
    # -------------------------------------------------------------------------
    _shadow_box(
        ax, 16.10, 7.26, 3.58, 2.24,
        "Tiered VRAM Admission",
        fc="#FFFFFF", ec=C_PLUM_DARK, title_fc=C_PLUM_DARK, header_h=0.38, fs_t=8.9, zorder=3.0,
    )
    # 3D HBM stack on left
    for hi, (hy, hf, hs) in enumerate([(7.58, C_PLUM_LIGHT, C_PLUM), (7.86, "#EDECF2", C_PLUM_LIGHT), (8.14, C_NAVY_LIGHT, C_STEEL)]):
        _iso_slab(ax, 16.26, hy, 0.96, 0.24, 0.14, 0.18, "#FFFFFF", hf, hs, ec=C_PLUM_DARK, lw=0.65, zorder=4.0 + hi * 0.2)
    ax.plot([16.18, 17.52], [8.10, 8.10], color=C_TERRA_DARK, lw=1.2, ls="--", zorder=4.8)
    ax.text(18.58, 8.16, "≤ 0.85 B: Resident\n(0 cache evictions)\nElse: 2-Slot DMA\nH2D k+1 ‖ Kern k", ha="center", va="center", fontsize=7.9, color=C_DARK, linespacing=1.24, zorder=4.6)

    _shadow_box(
        ax, 16.10, 6.36, 3.58, 0.78,
        fc=C_PLUM_BG, ec=C_PLUM, lw=0.95, zorder=3.0, shadow=True,
    )
    ax.text(17.52, 6.94, "Hybrid CPU+GPU Co-Run", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_PLUM_DARK, zorder=4.4)
    _bevel_bar(ax, 16.26, 6.46, 1.88, 0.28, fc=C_NAVY, ec="white", zorder=4.2)
    _bevel_bar(ax, 18.16, 6.46, 0.92, 0.28, fc=C_STEEL, ec="white", zorder=4.2)
    ax.text(17.20, 6.60, "γ GPU", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4.5)
    ax.text(18.62, 6.60, "1−γ", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4.5)
    _glyph_badge(ax, 19.38, 6.72, "‖", C_PLUM_DARK, radius=0.145, fs=8.2, zorder=5.0)

    # Bottom Exact Output plaque
    _bevel_bar(ax, 16.10, 5.66, 3.58, 0.58, fc=C_NAVY_DARK, ec=C_DARK, lw=0.9, zorder=4.2, rounding=0.06)
    ax.text(17.89, 6.06, "Exact Output (0% Error)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=4.6)
    ax.text(17.89, 5.80, "COUNT · SUM · AVG · STDDEV", ha="center", va="center", fontsize=7.5, color=C_NAVY_LIGHT, zorder=4.6)

    # Inter-stage routing arrows in clean corridors
    _arrow(ax, 2.43, 7.14, 2.43, 7.04, color=C_NAVY, lw=1.2)
    _arrow(ax, 4.56, 8.30, 5.22, 8.30, color=C_NAVY, label="active", ly=8.62, fs=8.0)
    _arrow(ax, 4.56, 6.32, 5.22, 7.72, color=C_NAVY_MID, rad=0.12, label="costs", lx=4.90, ly=7.02, fs=8.0)
    _arrow(ax, 6.39, 7.14, 6.39, 7.04, color=C_SAGE, lw=1.2)
    _arrow(ax, 8.83, 7.14, 8.83, 7.04, color=C_TERRA, lw=1.2)

    ax.plot([6.39, 6.39, 10.28, 10.64], [7.02, 7.08, 7.08, 8.15], color=C_SAGE, lw=1.35, zorder=6.5)
    _arrow(ax, 10.32, 7.22, 10.64, 8.15, color=C_SAGE, lw=1.35)
    ax.text(10.32, 7.06, "[lo, hi)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_SAGE_DARK,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=C_SAGE, lw=0.65), zorder=8.0)
    _arrow(ax, 9.98, 6.32, 10.64, 6.32, color=C_TERRA, label="B_Q", lx=10.31, ly=6.56, fs=8.0)

    _arrow(ax, 15.40, 8.30, 16.06, 8.30, color=C_SAGE, lw=1.35)
    _arrow(ax, 15.40, 6.50, 16.06, 7.82, color=C_TERRA, lw=1.25, rad=0.08)
    _arrow(ax, 15.40, 6.18, 16.06, 6.72, color=C_PLUM_DARK, lw=1.25)
    _arrow(ax, 17.89, 7.24, 17.89, 7.18, color=C_PLUM_DARK, lw=1.15)
    _arrow(ax, 17.89, 6.34, 17.89, 6.26, color=C_DARK, lw=1.2)

    # =========================================================================
    # Translucent Zoom Connector Wedges (y = 4.92 .. 5.52)
    # =========================================================================
    zoom_links = [
        ((5.85, 5.50), (9.45, 5.50), (0.30, 4.92), (6.40, 4.92), C_STEEL),
        ((10.95, 5.50), (15.10, 5.50), (6.95, 4.92), (13.10, 4.92), C_TERRA),
        ((16.15, 5.50), (19.65, 5.50), (13.65, 4.92), (19.70, 4.92), C_PLUM),
    ]
    for tl, tr, bl, br, zc in zoom_links:
        ax.add_patch(MplPolygon([tl, tr, br, bl], closed=True, facecolor=zc, edgecolor=zc, alpha=0.06, lw=0.75, ls=":", zorder=0.5))
        ax.plot([tl[0], bl[0]], [tl[1], bl[1]], color=zc, lw=0.85, ls=":", alpha=0.60, zorder=1.0)
        ax.plot([tr[0], br[0]], [tr[1], br[1]], color=zc, lw=0.85, ls=":", alpha=0.60, zorder=1.0)

    # =========================================================================
    # Bottom Row Deep-Dive Panels (y = 0.16 .. 4.92)
    # =========================================================================
    _shadow_box(
        ax, 0.18, 0.16, 6.36, 4.76,
        "(b) 3-Split Narrowing, Klein-4 Step & Rollback (§4.2)",
        fc=C_STEEL_BG, ec=C_STEEL_DARK, title_fc=C_STEEL_DARK, header_h=0.44, fs_t=9.8, zorder=1.5, shadow=True, rounding=0.10,
    )
    _shadow_box(
        ax, 6.82, 0.16, 6.42, 4.76,
        "(c) Shared-CSR Tile, Reduction & Parity (§5.1–5.2)",
        fc=C_TERRA_BG, ec=C_TERRA_DARK, title_fc=C_TERRA_DARK, header_h=0.44, fs_t=9.8, zorder=1.5, shadow=True, rounding=0.10,
    )
    _shadow_box(
        ax, 13.52, 0.16, 6.30, 4.76,
        "(d) Admission, 2-Slot Async DMA & Hybrid (§5.3)",
        fc=C_PLUM_BG, ec=C_PLUM_DARK, title_fc=C_PLUM_DARK, header_h=0.44, fs_t=9.8, zorder=1.5, shadow=True, rounding=0.10,
    )

    # --- Panel (b) internals ---
    ax.text(1.80, 4.30, "Active Shards 3-Split Narrowing", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_STEEL_DARK, zorder=4.2)
    for idx_s, (sy_p, tfc, ffc, sfc, slabel) in enumerate([
        (3.40, C_NAVY_LIGHT, C_NAVY, C_NAVY_DARK, "Shard p0"),
        (2.94, C_STEEL_LIGHT, C_STEEL, C_STEEL_DARK, "Shard p1"),
        (2.48, C_SAGE_LIGHT, C_SAGE, C_SAGE_DARK, "Shard p2"),
    ]):
        _iso_slab(ax, 0.42, sy_p, 2.74, 0.12, 0.08, 0.27, tfc, ffc, sfc, ec=C_DARK, lw=0.65, zorder=3.5)
        ax.text(0.50, sy_p + 0.135, slabel, ha="left", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=4.2)
        for xtick, tcol, tlbl in [(1.54, C_OCHRE_DARK, "m1"), (2.06, C_TERRA_DARK, "m2"), (2.64, C_PLUM_DARK, "m3")]:
            ax.plot([xtick, xtick], [sy_p, sy_p + 0.34], color="white", lw=1.6, zorder=4.3)
            ax.plot([xtick, xtick], [sy_p, sy_p + 0.34], color=tcol, lw=1.1, ls="--", zorder=4.4)
            if idx_s == 0:
                ax.text(xtick, sy_p + 0.37, tlbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=tcol, zorder=4.5)
    ax.text(1.86, 2.24, "O(log slice) bounds · no full scan", ha="center", va="center", fontsize=7.6, color=C_SLATE, zorder=4.2)

    # Top-right of Panel (b): True 4-state Klein-4 Hilbert Orientation Diagram
    _shadow_box(
        ax, 3.54, 2.24, 2.80, 2.10,
        "Klein-4 Hilbert Transitions",
        fc="#FFFFFF", ec=C_STEEL, title_fc=C_STEEL, header_h=0.36, fs_t=8.6, zorder=3.2,
    )
    h1 = _hilbert_norm(1)
    k4_pos = [(3.72, 3.16, 0, "ori 0"), (5.08, 3.16, 1, "ori 1"), (5.08, 2.40, 2, "ori 2"), (3.72, 2.40, 3, "ori 3")]
    for kx, ky, ori_i, olab in k4_pos:
        ax.add_patch(FancyBboxPatch((kx, ky), 0.72, 0.56, boxstyle="round,pad=0.01,rounding_size=0.04", fc=C_NAVY_BG, ec=C_STEEL, lw=0.75, zorder=4.0))
        rp = _rot_norm(h1, ori_i)
        ax.plot(kx + 0.14 + 0.44 * rp[:, 0], ky + 0.18 + 0.30 * rp[:, 1], color=C_NAVY_DARK, lw=1.45, solid_capstyle="round", zorder=4.4)
        ax.text(kx + 0.36, ky + 0.08, olab, ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_STEEL_DARK, zorder=4.5)
    _arrow(ax, 4.48, 3.44, 5.04, 3.44, color=C_STEEL_DARK, lw=1.0, zorder=4.6)
    _arrow(ax, 5.44, 3.12, 5.44, 2.99, color=C_STEEL_DARK, lw=1.0, zorder=4.6)
    _arrow(ax, 5.04, 2.68, 4.48, 2.68, color=C_STEEL_DARK, lw=1.0, zorder=4.6)
    _arrow(ax, 4.08, 2.99, 4.08, 3.12, color=C_STEEL_DARK, lw=1.0, zorder=4.6)

    # Bottom-left of Panel (b): Non-Speculative Pruning with 2-bar cost visual
    _shadow_box(
        ax, 0.38, 0.34, 2.94, 1.72,
        "Non-Speculative Pruning",
        fc=C_SAGE_BG, ec=C_SAGE, title_fc=C_SAGE, header_h=0.35, fs_t=8.6, zorder=3.2,
    )
    _bevel_bar(ax, 0.56, 1.24, 0.96, 0.24, fc=C_SAGE, ec="white", zorder=4.2)
    _bevel_bar(ax, 0.56, 0.92, 1.54, 0.24, fc=C_TERRA, ec="white", zorder=4.2)
    ax.text(1.04, 1.36, "C_pip", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4.5)
    ax.text(1.33, 1.04, "C_split", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4.5)
    ax.text(2.60, 1.20, "C_pip ≤ C_split\nPrune early!", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_SAGE_DARK, zorder=4.5)
    ax.text(1.85, 0.56, "Avoids speculative d_max descents", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK, zorder=4.5)

    # Bottom-right of Panel (b): Rollback Scratch Pool Stack Visual
    _shadow_box(
        ax, 3.54, 0.34, 2.80, 1.72,
        "Rollback Scratch Pool",
        fc=C_NAVY_BG, ec=C_NAVY, title_fc=C_NAVY, header_h=0.35, fs_t=8.6, zorder=3.2,
    )
    for si, (sx_p, sc_fc) in enumerate([(3.72, C_SAGE), (4.20, C_SAGE), (4.68, C_STEEL_LIGHT), (5.16, C_STEEL_LIGHT), (5.64, "#E2E8F0")]):
        ax.add_patch(Rectangle((sx_p, 1.12), 0.44, 0.30, facecolor=sc_fc, edgecolor=C_NAVY_DARK, lw=0.75, zorder=4.2))
    ax.annotate("", xy=(4.68, 1.46), xytext=(5.64, 1.46), arrowprops=dict(arrowstyle="->", color=C_TERRA_DARK, lw=1.3, connectionstyle="arc3,rad=0.35"), zorder=5.0)
    ax.text(4.68, 0.94, "↑ cursor σ", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TERRA_DARK, zorder=4.5)
    ax.text(4.94, 0.56, "C_ch ≥ C_leaf → reset σ (0 alloc)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK, zorder=4.5)

    # --- Panel (c) internals ---
    ax.text(8.16, 4.30, "Shared-CSR Schedule", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_TERRA_DARK, zorder=4.2)
    _iso_slab(ax, 7.04, 3.38, 2.22, 0.14, 0.08, 0.48, C_NAVY_LIGHT, C_NAVY, C_NAVY_DARK, ec=C_DARK, lw=0.7, zorder=3.6)
    ax.text(8.15, 3.68, "Cell c [p0, p1)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=4.4)
    ax.text(8.15, 3.48, "csr_off[c .. c+1)", ha="center", va="center", fontsize=7.6, color=C_NAVY_LIGHT, zorder=4.4)
    for py_q, qtxt, qcol in [(2.68, "Q1: (r1, E_c,Q1)", C_NAVY), (2.22, "Q2: (r2, E_c,Q2)", C_PLUM), (1.76, "Q3: (r3, E_c,Q3)", C_SAGE)]:
        _bevel_bar(ax, 7.22, py_q, 2.02, 0.34, fc="#FFFFFF", ec=qcol, lw=0.95, zorder=3.6, rounding=0.04)
        ax.text(8.23, py_q + 0.17, qtxt, ha="center", va="center", fontsize=7.9, fontweight="bold", color=qcol, zorder=4.2)
        _arrow(ax, 7.08, 3.36, 7.21, py_q + 0.17, color=qcol, lw=1.05, zorder=4.4)

    # Top-right of Panel (c): 3D Extruded 256-Thread Block Tile
    ax.text(11.30, 4.30, "128-Thread GPU Block Tile", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_NAVY_DARK, zorder=4.2)
    tile_top = _iso_slab(ax, 9.68, 2.74, 2.94, 0.32, 0.20, 0.68, "#F8FAFC", "#FFFFFF", "#DCE4ED", ec=C_NAVY_DARK, lw=0.85, zorder=3.5)
    cw_g, ch_g = (2.94 - 0.22) / 8.0, (0.68 - 0.12) / 3.0
    rng_g = np.random.default_rng(7)
    for gr in range(3):
        for gc in range(8):
            act = rng_g.random() > 0.22
            ax.add_patch(Rectangle(
                (9.68 + 0.11 + gc * cw_g, 2.74 + 0.06 + gr * ch_g), cw_g * 0.86, ch_g * 0.82,
                facecolor=C_STEEL if act else "#E2E8F0", edgecolor="white", lw=0.35, zorder=4.0,
            ))
    ax.text(11.32, 3.84, "Load (x_i, y_i) once → iterate ci", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_NAVY_DARK, zorder=4.4)

    # Middle-right of Panel (c): Division-Free Parity with mini geometric cell graphic
    _shadow_box(
        ax, 9.68, 1.30, 3.36, 1.24,
        "Division-Free Orientation Parity",
        fc="#FFFFFF", ec=C_TERRA_DARK, title_fc=C_TERRA_DARK, header_h=0.35, fs_t=8.6, zorder=3.2,
    )
    ax.add_patch(Rectangle((9.84, 1.42), 0.68, 0.68, facecolor="#FFFDFB", edgecolor=C_TERRA, lw=0.95, zorder=4.2))
    ax.plot([9.90, 10.44], [1.96, 1.54], color=C_NAVY_DARK, lw=1.4, zorder=4.4)
    ax.annotate("", xy=(10.38, 1.94), xytext=(9.94, 1.52), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.15), zorder=4.5)
    ax.scatter([10.16], [1.73], s=26, marker="X", color=C_TERRA_DARK, zorder=4.6)
    ax.text(
        11.82, 1.76,
        "o_p·o_r < 0  &  --fmad=false\n0/874 discrepancy vs Shapely",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DARK, linespacing=1.24, zorder=4.4,
    )

    # Bottom of Panel (c): Visual 3-stage Shared Memory Reduction Funnel
    funnel_steps = [
        (7.04, 1.78, "128-th Mask", C_STEEL),
        (9.12, 1.88, "__shared__ s_attr", C_SAGE),
        (11.30, 1.74, "1 atomicAdd", C_NAVY_DARK),
    ]
    for fx, fw, flab, fcol in funnel_steps:
        _bevel_bar(ax, fx, 0.36, fw, 0.62, fc=fcol, ec="white", zorder=4.2, rounding=0.06)
        ax.text(fx + fw * 0.5, 0.67, flab, ha="center", va="center", fontsize=8.1, fontweight="bold", color="white", zorder=4.6)
    _arrow(ax, 8.84, 0.67, 9.10, 0.67, color=C_DARK, lw=1.15, zorder=5.0)
    _arrow(ax, 11.02, 0.67, 11.28, 0.67, color=C_DARK, lw=1.15, zorder=5.0)
    ax.text(9.00, 1.12, "skip sum = 0", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_SAGE_DARK, zorder=4.5)

    _arrow(ax, 9.30, 3.55, 9.65, 3.32, color=C_TERRA_DARK, lw=1.2, zorder=5.0)
    _arrow(ax, 11.32, 2.84, 11.32, 2.58, color=C_TERRA_DARK, lw=1.2, zorder=5.0)
    _arrow(ax, 11.32, 1.28, 11.32, 1.02, color=C_SAGE_DARK, lw=1.2, zorder=5.0)

    # --- Panel (d) internals ---
    _shadow_box(
        ax, 13.74, 3.68, 5.86, 0.64,
        fc="#FFFFFF", ec=C_PLUM_DARK, lw=0.95, zorder=3.2, shadow=True,
    )
    ax.text(
        16.67, 4.00,
        r"Admission: $\Sigma\,(16 + 8|\mathcal{A}| + 8|\mathcal{A}_{\mathrm{sq}}|)\,N_p \leq 0.85\,B$ → Resident",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_PLUM_DARK, zorder=4.5,
    )

    ax.text(16.67, 3.44, "Persistent 2-Slot Pinned DMA Overlap (Streaming)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_DARK, zorder=4.2)
    gx0 = 14.86
    ax.text(13.78, 2.98, "Stream 0", ha="left", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY, zorder=4.2)
    ax.text(13.78, 2.46, "Stream 1", ha="left", va="center", fontsize=8.2, fontweight="bold", color=C_SAGE_DARK, zorder=4.2)

    gantt_bars = [
        (0.0, 0.98, 2.80, C_PLUM, "H2D B0"),
        (1.02, 1.18, 2.80, C_NAVY, "Kern B0"),
        (2.24, 0.98, 2.80, C_PLUM, "H2D B2"),
        (3.26, 1.18, 2.80, C_NAVY, "Kern B2"),
        (0.95, 0.98, 2.28, "#827896", "H2D B1"),
        (1.97, 1.18, 2.28, C_SAGE, "Kern B1"),
        (3.19, 0.98, 2.28, "#827896", "H2D B3"),
        (4.21, 0.86, 2.28, C_SAGE, "Kern B3"),
    ]
    for ts, td, gy, gc, glbl in gantt_bars:
        bx_g = gx0 + ts * 0.91
        bw_g = td * 0.89
        _bevel_bar(ax, bx_g, gy, bw_g, 0.36, fc=gc, ec="white", lw=0.65, zorder=4.2, rounding=0.04)
        ax.text(bx_g + bw_g * 0.5, gy + 0.18, glbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=4.6)

    # Vertical dashed overlap indicator lines
    for tx_g in (gx0 + 1.02 * 0.91, gx0 + 2.24 * 0.91, gx0 + 3.26 * 0.91):
        ax.plot([tx_g, tx_g], [2.22, 3.20], color=C_MUTED, lw=0.7, ls=":", zorder=3.8)
    _arrow(ax, 14.86, 2.12, 19.60, 2.12, color=C_MUTED, lw=1.1, zorder=4.4)
    ax.text(19.58, 1.94, "Time → (H2D hidden behind GPU)", ha="right", va="center", fontsize=7.7, color=C_SLATE, zorder=4.4)

    ax.text(16.67, 1.62, "Throughput-Proportional Hybrid CPU+GPU Co-Run", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_DARK, zorder=4.2)
    _bevel_bar(ax, 13.78, 1.06, 4.02, 0.40, fc=C_NAVY, ec="white", zorder=4.2)
    ax.text(15.79, 1.26, "GPU CSR Slice: γ = r_gpu / (r_gpu + r_cpu)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=4.6)
    _bevel_bar(ax, 17.84, 1.06, 1.74, 0.40, fc=C_STEEL, ec="white", zorder=4.2)
    ax.text(18.71, 1.26, "CPU: 1 − γ", ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=4.6)

    _shadow_box(
        ax, 13.78, 0.36, 5.80, 0.50,
        fc=C_SAGE_BG, ec=C_SAGE_DARK, lw=0.9, zorder=3.5, shadow=True, rounding=0.06,
    )
    ax.text(16.68, 0.61, "Flat latency across 128×–256× VRAM · −24.2% to −37.1% H2D",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_SAGE_DARK, zorder=4.5)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, dpi=300)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)


def draw_local_parity(
    out_pdf: Path,
    preview_png: Path | None = None,
    cache_path: Path = Path("results/real_map_cache.npz"),
    meta_path: Path = Path("results/real_map_meta.json"),
    counties_pq: Path = Path("data_out/polygons/cn_counties.parquet"),
    provinces_pq: Path = Path("data_out/polygons/cn_provinces.parquet"),
    nine_dash_pq: Path = Path("data_out/polygons/cn_nine_dash_line.parquet"),
) -> None:
    _apply_tnr_rcparams()

    cache = np.load(cache_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    county_counts = cache["county_counts"]
    sel_idx = int(cache["sel_idx"])
    bnd_cells = cache["bnd_cells"]
    int_cells = cache["int_cells"]
    poi_x = cache["poi_x"]
    poi_y = cache["poi_y"]

    tbl_c = pq.read_table(counties_pq)
    geoms_c = shapely.from_wkb(tbl_c["wkb"].to_pylist())
    tbl_p = pq.read_table(provinces_pq)
    geoms_p = shapely.from_wkb(tbl_p["wkb"].to_pylist())
    tbl_nd = pq.read_table(nine_dash_pq)
    nine_dash_geoms = shapely.from_wkb(tbl_nd["wkb"].to_pylist())
    nine_dash_lines = []
    for ng in nine_dash_geoms:
        for part in (ng.geoms if ng.geom_type == "MultiLineString" else [ng]):
            coords = np.asarray(part.coords)
            if len(coords) >= 2:
                nine_dash_lines.append(coords)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3,
        figsize=(13.6, 4.50),
        gridspec_kw={"width_ratios": [1.18, 1.04, 0.96], "wspace": 0.16},
    )

    # =========================================================================
    # Panel (a): Real China Choropleth (65.27M POIs x 2,891 Counties) + 9-Dash
    # =========================================================================
    patches_c, values_c = [], []
    cmap = plt.get_cmap("GnBu")
    for idx_g, g in enumerate(geoms_c):
        val = float(np.log10(max(int(county_counts[idx_g]), 1)))
        for part in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            coords = np.asarray(part.exterior.coords)
            if len(coords) >= 3:
                patches_c.append(MplPolygon(coords, closed=True))
                values_c.append(val)

    pc = PatchCollection(patches_c, cmap=cmap, edgecolor="#94A3B8", linewidth=0.14, zorder=2)
    pc.set_array(np.asarray(values_c))
    pc.set_clim(2.2, 5.45)
    ax1.add_collection(pc)

    prov_patches = []
    for gp in geoms_p:
        for part in (gp.geoms if gp.geom_type == "MultiPolygon" else [gp]):
            coords = np.asarray(part.exterior.coords)
            if len(coords) >= 3:
                prov_patches.append(MplPolygon(coords, closed=True))
    ax1.add_collection(PatchCollection(
        prov_patches, facecolor="none", edgecolor=C_SLATE, linewidth=0.52, alpha=0.85, zorder=3
    ))

    # Overlay nine-dash / ten-dash maritime boundary lines on main map (segs >= 17.2N intact)
    for coords in nine_dash_lines:
        ax1.plot(coords[:, 0], coords[:, 1], color=C_DARK, linewidth=1.35, solid_capstyle="round", zorder=5)

    sg = geoms_c[sel_idx]
    gx0, gy0, gx1, gy1 = sg.bounds
    pad_box = 1.65
    ax1.add_patch(Rectangle(
        (gx0 - pad_box, gy0 - pad_box * 0.75),
        (gx1 - gx0) + 2 * pad_box,
        (gy1 - gy0) + 1.5 * pad_box,
        facecolor="none", edgecolor=C_TERRA_DARK, linewidth=1.8, zorder=6,
    ))
    ax1.annotate(
        "Zoom:\nBeijing",
        xy=(gx1 + pad_box, gy1 + pad_box * 0.5),
        xytext=(124.2, 45.2),
        fontsize=8.3, fontweight="bold", color=C_TERRA_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TERRA_DARK, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TERRA_DARK, lw=1.15),
        zorder=7,
    )

    ax1.set_xlim(72.5, 138.0)
    ax1.set_ylim(17.2, 54.5)
    ax1.set_aspect(1.0 / np.cos(np.radians(35.0)))
    ax1.set_xticks([80, 100, 120])
    ax1.set_xticklabels(["80°E", "100°E", "120°E"], fontsize=8.6, color=C_SLATE)
    ax1.set_yticks([25, 35, 45])
    ax1.set_yticklabels(["25°N", "35°N", "45°N"], fontsize=8.6, color=C_SLATE)
    ax1.tick_params(length=3.0, pad=2.5)
    ax1.set_facecolor("#F4F7FA")
    for sp in ("top", "right", "left", "bottom"):
        ax1.spines[sp].set_color(C_BORDER)
        ax1.spines[sp].set_linewidth(0.85)
    ax1.set_title("(a) National Exact Query: 65.27M POIs × 2,891 Counties", fontsize=10.6, fontweight="bold", pad=10)

    ax1.text(
        0.028, 0.965,
        f"Total Matched: {meta['total_poi_in_counties']/1e6:.2f}M POIs\nMedian/County: {meta['median_county_pois']:,} · 0% Error",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.1, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_NAVY, lw=0.8, alpha=0.94), zorder=8,
    )

    cax = ax1.inset_axes([0.045, 0.11, 0.35, 0.046])
    cbar = fig.colorbar(pc, cax=cax, orientation="horizontal")
    cbar.set_ticks([2.5, 3.5, 4.5, 5.4])
    cbar.set_ticklabels(["300", "3k", "30k", "250k"])
    cbar.ax.tick_params(labelsize=7.5, pad=1.5, length=2.2)
    cax.set_title("Exact POIs / County", fontsize=7.8, fontweight="bold", color=C_DARK, pad=3.0)

    # Standard Chinese South China Sea (南海诸岛) inset flush bottom-right of ax1
    ax_scs = ax1.inset_axes([1.0 - 0.193, 0.0, 0.193, 0.398], zorder=9)
    ax_scs.set_xlim(105.5, 123.5)
    ax_scs.set_ylim(-0.2, 25.6)
    ax_scs.set_aspect(1.0 / np.cos(np.radians(13.5)), adjustable="box")
    ax_scs.set_anchor("SE")
    ax_scs.set_facecolor("#EEF3F8")
    ax_scs.set_xticks([])
    ax_scs.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_scs.spines[sp].set_color("#475569")
        ax_scs.spines[sp].set_linewidth(0.85)

    scs_patches, scs_values = [], []
    scs_isl_patches, scs_isl_values = [], []
    for idx_g, g in enumerate(geoms_c):
        bx0, by0, bx1, by1 = g.bounds
        if bx1 < 105.0 or bx0 > 124.0 or by1 < 0.0 or by0 > 26.0:
            continue
        val = float(np.log10(max(int(county_counts[idx_g]), 1)))
        is_scs_island = by0 < 18.0
        for part in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            px0, py0, px1, py1 = part.bounds
            if px1 < 105.0 or px0 > 124.0 or py1 < 0.0 or py0 > 26.0:
                continue
            coords = np.asarray(part.exterior.coords)
            if len(coords) >= 3:
                if is_scs_island:
                    scs_isl_patches.append(MplPolygon(coords, closed=True))
                    scs_isl_values.append(val)
                else:
                    scs_patches.append(MplPolygon(coords, closed=True))
                    scs_values.append(val)

    if scs_patches:
        pc_scs = PatchCollection(scs_patches, cmap=cmap, edgecolor="#64748B", linewidth=0.18, zorder=2)
        pc_scs.set_array(np.asarray(scs_values))
        pc_scs.set_clim(2.2, 5.45)
        ax_scs.add_collection(pc_scs)
    if scs_isl_patches:
        pc_scs_isl = PatchCollection(scs_isl_patches, cmap=cmap, edgecolor=C_SLATE, linewidth=0.45, zorder=3)
        pc_scs_isl.set_array(np.asarray(scs_isl_values))
        pc_scs_isl.set_clim(2.2, 5.45)
        ax_scs.add_collection(pc_scs_isl)

    scs_prov_patches = []
    for gp in geoms_p:
        bx0, by0, bx1, by1 = gp.bounds
        if bx1 < 105.0 or bx0 > 124.0 or by1 < 0.0 or by0 > 26.0:
            continue
        for part in (gp.geoms if gp.geom_type == "MultiPolygon" else [gp]):
            px0, py0, px1, py1 = part.bounds
            if px1 < 105.0 or px0 > 124.0 or py1 < 0.0 or py0 > 26.0:
                continue
            coords = np.asarray(part.exterior.coords)
            if len(coords) >= 3:
                scs_prov_patches.append(MplPolygon(coords, closed=True))
    if scs_prov_patches:
        ax_scs.add_collection(PatchCollection(
            scs_prov_patches, facecolor="none", edgecolor=C_SLATE, linewidth=0.42, alpha=0.85, zorder=4
        ))

    for coords in nine_dash_lines:
        ax_scs.plot(coords[:, 0], coords[:, 1], color=C_DARK, linewidth=1.55, solid_capstyle="round", zorder=6)

    ax_scs.text(
        114.5, 0.35, "South China Sea",
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_SLATE, zorder=7,
    )

    # =========================================================================
    # Panel (b): Real DP Quadtree Covering on Haidian Dist., Beijing
    # =========================================================================
    w_pad_x = (gx1 - gx0) * 0.24
    w_pad_y = (gy1 - gy0) * 0.24
    vx0, vx1 = gx0 - w_pad_x, gx1 + w_pad_x
    vy0, vy1 = gy0 - w_pad_y, gy1 + w_pad_y

    neigh_patches = []
    for idx_g, g in enumerate(geoms_c):
        if idx_g == sel_idx:
            continue
        bx0, by0, bx1, by1 = g.bounds
        if bx1 < vx0 or bx0 > vx1 or by1 < vy0 or by0 > vy1:
            continue
        for part in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            coords = np.asarray(part.exterior.coords)
            if len(coords) >= 3:
                neigh_patches.append(MplPolygon(coords, closed=True))
    ax2.add_collection(PatchCollection(
        neigh_patches, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.55, zorder=1
    ))

    sel_patches = []
    for part in (sg.geoms if sg.geom_type == "MultiPolygon" else [sg]):
        coords = np.asarray(part.exterior.coords)
        if len(coords) >= 3:
            sel_patches.append(MplPolygon(coords, closed=True))
    ax2.add_collection(PatchCollection(
        sel_patches, facecolor=C_NAVY_BG, edgecolor=C_NAVY, linewidth=2.0, alpha=0.68, zorder=2
    ))

    mask_v = (poi_x >= vx0) & (poi_x <= vx1) & (poi_y >= vy0) & (poi_y <= vy1)
    ax2.scatter(poi_x[mask_v], poi_y[mask_v], s=1.5, color=C_DARK, alpha=0.22, edgecolors="none", zorder=3)

    depth_styles = {
        8: ("#D6B478", "#8F6D34", 0.22, 1.05),
        9: ("#C98B62", "#9B5A3C", 0.25, 1.15),
        10: (C_TERRA, C_TERRA_DARK, 0.28, 1.25),
        11: (C_TERRA_DARK, "#5E2C1B", 0.34, 1.35),
    }
    for row in bnd_cells:
        bx0, by0, bx1, by1, d_val = float(row[0]), float(row[1]), float(row[2]), float(row[3]), int(row[4])
        fc_d, ec_d, al_d, lw_d = depth_styles.get(d_val, (C_TERRA, C_TERRA_DARK, 0.28, 1.1))
        ax2.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, facecolor=fc_d, alpha=al_d, edgecolor=ec_d, linewidth=lw_d, zorder=4))

    d8_cells = [r for r in bnd_cells if int(r[4]) == 8]
    d11_cells = [r for r in bnd_cells if int(r[4]) == 11]
    if d8_cells:
        c8 = d8_cells[0]
        cx8 = 0.5 * (max(c8[0], vx0) + min(c8[2], vx1))
        cy8 = 0.5 * (max(c8[1], vy0) + min(c8[3], vy1))
        ax2.text(
            cx8, cy8, "d=8\nEarly Stop", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#6B5021",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#8F6D34", lw=0.7, alpha=0.90), zorder=6,
        )
    if d11_cells:
        c11 = d11_cells[0]
        ax2.annotate(
            "d=11 hotspot",
            xy=(0.5 * (c11[0] + c11[2]), 0.5 * (c11[1] + c11[3])),
            xytext=(vx1 - 0.015 * (vx1 - vx0), vy0 + 0.13 * (vy1 - vy0)),
            ha="right", va="bottom", fontsize=7.8, fontweight="bold", color="#5E2C1B",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_TERRA_DARK, lw=0.75),
            arrowprops=dict(arrowstyle="->", color=C_TERRA_DARK, lw=0.95),
            zorder=8,
        )

    runs_by_id: dict[int, list[tuple[float, float]]] = {}
    for row in int_cells:
        ix0, iy0, ix1, iy1, _, rid, cxw, cyw = row
        ax2.add_patch(Rectangle((ix0, iy0), ix1 - ix0, iy1 - iy0, facecolor=C_SAGE, alpha=0.28, edgecolor=C_SAGE_DARK, linewidth=1.4, zorder=5))
        runs_by_id.setdefault(int(rid), []).append((float(cxw), float(cyw)))
    for rid, pts_r in runs_by_id.items():
        pts_a = np.asarray(pts_r)
        ax2.plot(pts_a[:, 0], pts_a[:, 1], color="#1C3D38", lw=2.0, ls="-", zorder=6)
        ax2.scatter(pts_a[:, 0], pts_a[:, 1], s=18, color="#1C3D38", zorder=7)

    if len(bnd_cells):
        d10_cells = [r for r in bnd_cells if int(r[4]) == 10]
        target_c = d10_cells[0] if d10_cells else bnd_cells[-1]
        ax2.add_patch(Rectangle(
            (target_c[0], target_c[1]), target_c[2] - target_c[0], target_c[3] - target_c[1],
            facecolor="none", edgecolor=C_DARK, linewidth=1.8, linestyle="--", zorder=7,
        ))

    ax2.set_xlim(vx0, vx1)
    ax2.set_ylim(vy0, vy1)
    ax2.set_aspect(1.0 / np.cos(np.radians(40.0)))
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax2.spines[sp].set_color(C_BORDER)
        ax2.spines[sp].set_linewidth(0.85)
    ax2.set_title(f"(b) Real DP Cover: {meta['selected_en']}", fontsize=10.6, fontweight="bold", pad=10)

    ax2.text(
        0.025, 0.975,
        f"Exact: {meta['selected_count']:,} POIs ({meta['selected_area_km2']:.0f} km²)\n"
        f"{meta['raw_interior_cells']} int → {meta['merged_interior_runs']} runs | {meta['boundary_cells']} bnd (d{meta['boundary_depth_min']}–d{meta['boundary_depth_max']})",
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_NAVY, lw=0.75, alpha=0.95), zorder=8,
    )
    leg_handles = [
        Rectangle((0, 0), 1, 1, fc=C_SAGE, alpha=0.40, ec=C_SAGE_DARK, lw=1.0, label="Int. Run O(1)"),
        Rectangle((0, 0), 1, 1, fc="#D6B478", alpha=0.38, ec="#8F6D34", lw=1.0, label="Early Stop (d8)"),
        Rectangle((0, 0), 1, 1, fc=C_TERRA_DARK, alpha=0.42, ec="#5E2C1B", lw=1.0, label="Deep Split (d10–11)"),
    ]
    ax2.legend(handles=leg_handles, loc="lower left", fontsize=7.4, frameon=True, framealpha=0.95, edgecolor=C_SHADOW)

    con_ab = ConnectionPatch(
        xyA=(gx1 + pad_box, 0.5 * (gy0 + gy1)), coordsA=ax1.transData,
        xyB=(vx0, vy0 + 0.62 * (vy1 - vy0)), coordsB=ax2.transData,
        arrowstyle="-|>", mutation_scale=10.5, color=C_TERRA_DARK, lw=1.15, ls="--", alpha=0.82,
    )
    fig.add_artist(con_ab)

    # =========================================================================
    # Panel (c): Zoomed Boundary Cell — Local-Edge Parity & Shared-CSR
    # =========================================================================
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.0, 1.0)
    ax3.set_aspect("equal")
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax3.spines[sp].set_color(C_BORDER)
        ax3.spines[sp].set_linewidth(0.85)
    ax3.set_title("(c) Local-Edge Parity & Shared-CSR Cell", fontsize=10.6, fontweight="bold", pad=10)

    c0, c1 = 0.22, 0.78
    ax3.add_patch(Rectangle((c0, c0), c1 - c0, c1 - c0, facecolor="#FDF9F6", edgecolor=C_TERRA, linewidth=2.0, zorder=2))
    ax3.text(0.24, 0.740, "Shared Cell c [p0, p1)", fontsize=8.8, fontweight="bold", color=C_TERRA_DARK, zorder=6)

    q1_pre = np.array([[0.05, 0.30], [0.22, 0.44]])
    q1_loc = np.array([[0.22, 0.44], [0.54, 0.50], [0.64, 0.78]])
    q1_post = np.array([[0.64, 0.78], [0.85, 0.94], [0.12, 0.95]])
    ax3.plot(q1_pre[:, 0], q1_pre[:, 1], color=C_BORDER, lw=1.2, ls="--", zorder=3)
    ax3.plot(q1_post[:, 0], q1_post[:, 1], color=C_BORDER, lw=1.2, ls="--", zorder=3, label=r"Pruned global ($E \setminus E_c$)")
    ax3.plot(q1_loc[:, 0], q1_loc[:, 1], color=C_NAVY, lw=2.6, zorder=4, label=r"Local $E_{c,Q_1}$ (2 segs)")

    q2_pre = np.array([[0.38, 0.08], [0.46, 0.22]])
    q2_loc = np.array([[0.46, 0.22], [0.78, 0.62]])
    q2_post = np.array([[0.78, 0.62], [0.95, 0.74]])
    ax3.plot(q2_pre[:, 0], q2_pre[:, 1], color=C_BORDER, lw=1.1, ls="--", zorder=3)
    ax3.plot(q2_post[:, 0], q2_post[:, 1], color=C_BORDER, lw=1.1, ls="--", zorder=3)
    ax3.plot(q2_loc[:, 0], q2_loc[:, 1], color=C_PLUM, lw=2.4, ls="-.", zorder=4, label=r"Shared CSR $Q_2$ ($E_{c,Q_2}$)")

    rx, ry = 0.29, 0.62
    px_pt, py_pt = 0.61, 0.34
    ax3.scatter([rx], [ry], s=66, marker="s", color=C_SAGE, edgecolor=C_DARK, lw=0.8, zorder=7)
    ax3.text(rx + 0.03, ry + 0.025, r"Ref $r_c$ ($r_{\mathrm{in}}=1$)", fontsize=8.4, fontweight="bold", color=C_SAGE_DARK, zorder=7)

    ax3.scatter([px_pt], [py_pt], s=62, marker="o", color=C_TERRA, edgecolor=C_DARK, lw=0.8, zorder=7)
    ax3.text(px_pt + 0.025, py_pt - 0.035, r"Point $p$", fontsize=8.4, fontweight="bold", color=C_TERRA_DARK, zorder=7)

    ax3.add_patch(FancyArrowPatch((rx, ry), (px_pt, py_pt), arrowstyle="-|>", mutation_scale=12, color=C_DARK, lw=1.7, zorder=6))
    a1 = np.array([[px_pt - rx, -(0.54 - 0.22)], [py_pt - ry, -(0.50 - 0.44)]])
    b1 = np.array([0.22 - rx, 0.44 - ry])
    t_hit, _ = np.linalg.solve(a1, b1)
    ix = rx + t_hit * (px_pt - rx)
    iy = ry + t_hit * (py_pt - ry)
    ax3.scatter([ix], [iy], s=86, marker="X", color=C_TERRA_DARK, edgecolor="white", lw=0.7, zorder=8)
    ax3.annotate(
        "1 crossing (o_p·o_r < 0)\n→ in = r_in XOR 1 = 0",
        xy=(ix, iy), xytext=(0.41, 0.855),
        fontsize=7.8, fontweight="bold", color=C_TERRA_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TERRA_DARK, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TERRA_DARK, lw=1.05), zorder=8,
    )

    ax3.text(
        0.50, 0.042,
        "Shared CSR: (x, y) read once → Q1, Q2 | --fmad=false",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_PLUM_DARK,
        bbox=dict(boxstyle="round,pad=0.16", fc=C_PLUM_BG, ec=C_PLUM, lw=0.85), zorder=7,
    )
    ax3.legend(loc="lower left", bbox_to_anchor=(0.01, 0.092), fontsize=7.2, frameon=True, framealpha=0.95, edgecolor=C_SHADOW)

    if len(bnd_cells):
        con_bc = ConnectionPatch(
            xyA=(target_c[2], 0.5 * (target_c[1] + target_c[3])), coordsA=ax2.transData,
            xyB=(c0, 0.50), coordsB=ax3.transData,
            arrowstyle="-|>", mutation_scale=10.5, color=C_DARK, lw=1.05, ls="--", alpha=0.82,
        )
        fig.add_artist(con_bc)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, dpi=300)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper")
    ap.add_argument("--preview-dir", default="")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--data-dir", default="data_out")
    args = ap.parse_args()

    fig_dir = Path(args.paper_dir) / "figures"
    prev_dir = Path(args.preview_dir) if args.preview_dir else None
    res_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    draw_architecture(
        fig_dir / "fig_architecture.pdf",
        (prev_dir / "fig_architecture_preview.png") if prev_dir else None,
    )
    draw_local_parity(
        fig_dir / "fig_local_parity.pdf",
        (prev_dir / "fig_local_parity_preview.png") if prev_dir else None,
        cache_path=res_dir / "real_map_cache.npz",
        meta_path=res_dir / "real_map_meta.json",
        counties_pq=data_dir / "polygons" / "cn_counties.parquet",
        provinces_pq=data_dir / "polygons" / "cn_provinces.parquet",
        nine_dash_pq=data_dir / "polygons" / "cn_nine_dash_line.parquet",
    )
    print(f"Generated figures in {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
