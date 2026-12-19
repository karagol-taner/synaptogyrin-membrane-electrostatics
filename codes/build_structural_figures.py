#!/usr/bin/env python3

import json
import os
import re
import struct
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import font_manager, rcParams
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
REND = os.path.join(FIG, "renders")
PYMOL_PY = os.environ.get("PYMOL_PYTHON", sys.executable)
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")


def configure_arial():
    candidates = [
        d for d in (
            os.environ.get("SYNGR_FONT_DIR", ""),
            "/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/usr/share/fonts/truetype/msttcorefonts",
        ) if d
    ]
    faces = ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf")
    for d in candidates:
        if all(os.path.isfile(os.path.join(d, f)) for f in faces):
            font_manager.fontManager.ttflist = [
                fe for fe in font_manager.fontManager.ttflist if fe.name.lower() != "arial"
            ]
            for f in faces:
                font_manager.fontManager.addfont(os.path.join(d, f))
            if hasattr(font_manager, "_findfont_cached"):
                font_manager._findfont_cached.cache_clear()
            rcParams["font.family"] = "Arial"
            break
    else:
        rcParams["font.family"] = "sans-serif"
    rcParams["pdf.fonttype"] = 42
    rcParams["ps.fonttype"] = 42
    rcParams["svg.fonttype"] = "none"
    rcParams["svg.hashsalt"] = "synaptogyrin-2026"


configure_arial()


INK = "#111827"
MUTED = "#475569"
GRID = "#E5E7EB"
WHITE = "#FFFFFF"
SLATE_LINE = "#64748B"
SLATE_FAINT = "#CBD5E1"
HATCH_FILL = "#E2E8F0"
TM_TRACK_FILL = "#D6E6F4"
TM_TRACK_EDGE = "#1D4E89"
PH_WIN_FILL = "#F5F3FA"
PH_WIN_LINE = "#6A51A3"

CB_RED = "#B2182B"
CB_BLUE = "#2166AC"
CB_PURPLE = "#762A83"
CB_GREEN = "#1B7837"
CB_BROWN = "#8C510A"
CB_OCHRE = "#BF812D"
CB_TEAL = "#01665E"
CB_GREY = "#636363"
CB_PALE = "#E2E8F0"

CMAP_PUBU = LinearSegmentedColormap.from_list("cb_pubu", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#084594"])
CMAP_PRGN = LinearSegmentedColormap.from_list("cb_prgn", ["#762A83", "#C2A5CF", "#F7F7F7", "#A6DBA0", "#1B7837"])

ISO_COL = {
    "SYNGR1": CB_RED,
    "SYNGR2": CB_BROWN,
    "SYNGR3": CB_BLUE,
    "SYNGR4": CB_GREEN,
}
ISO_MARK = {"SYNGR1": "o", "SYNGR2": "s", "SYNGR3": "^", "SYNGR4": "D"}
ISO_LS = {"SYNGR1": "-", "SYNGR2": "--", "SYNGR3": "-", "SYNGR4": "-."}

rcParams.update({
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "savefig.dpi": 400,
    "font.size": 7.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.7,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 6.9,
})

_KEEP_PNG = {
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA",
    b"cHRM", b"sRGB", b"iCCP", b"pHYs", b"bKGD", b"sBIT",
}


def strip_png_chunks(path):
    d = open(path, "rb").read()
    if d[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"STOP: {path} is not a valid PNG")
    out, i = [d[:8]], 8
    while i < len(d):
        ln = struct.unpack(">I", d[i:i + 4])[0]
        typ = d[i + 4:i + 8]
        end = i + 12 + ln
        if typ in _KEEP_PNG:
            out.append(d[i:end])
        i = end
        if typ == b"IEND":
            break
    open(path, "wb").write(b"".join(out))


def clean_svg(path):
    txt = open(path).read()
    txt = re.sub(r"<metadata>.*?</metadata>", "", txt, flags=re.DOTALL)
    open(path, "w").write(txt)


def save_clean(fig, stem):
    png_p = os.path.join(FIG, f"{stem}.png")
    svg_p = os.path.join(FIG, f"{stem}.svg")
    fig.savefig(png_p, dpi=400)
    fig.savefig(svg_p, metadata={"Date": None})
    plt.close(fig)
    strip_png_chunks(png_p)
    clean_svg(svg_p)
    im = Image.open(png_p)
    w_px, h_px = im.size
    box = im.convert("L").point(lambda v: 255 if v < 115 else 0).getbbox()
    if box is None or min(box[0], box[1], w_px - box[2], h_px - box[3]) < 22:
        raise SystemExit(f"STOP: {stem}.png margin < 22 px: {(box[0], box[1], w_px - box[2], h_px - box[3]) if box else None}")


def fig_letter(fig, x_fig, y_fig, letter):
    fig.text(x_fig, y_fig, letter, fontsize=11.0, fontweight="bold", color=INK, ha="left", va="top")


def crop_horiz(img, pad=18):
    rgb = img[:, :, :3]
    mask = np.any(rgb < 0.985, axis=2)
    cols = np.where(mask.any(axis=0))[0]
    if len(cols) == 0:
        return img
    c0 = max(0, int(cols[0]) - pad)
    c1 = min(img.shape[1], int(cols[-1]) + pad + 1)
    return img[:, c0:c1]


def draw_bilayer_gauge(ax_bg, y_lo, y_hi, full_labels=True):

    y_mid = 0.5 * (y_lo + y_hi)
    ax_bg.axhline(y_hi, xmin=0.042, xmax=0.99, color=SLATE_LINE, lw=0.85, ls=(0, (4, 2.2)), zorder=1)
    ax_bg.axhline(y_mid, xmin=0.042, xmax=0.99, color=SLATE_FAINT, lw=0.65, ls=":", zorder=1)
    ax_bg.axhline(y_lo, xmin=0.042, xmax=0.99, color=SLATE_LINE, lw=0.85, ls=(0, (4, 2.2)), zorder=1)
    gx, gw = 0.024, 0.011
    ax_bg.add_patch(Rectangle((gx, y_lo), gw, y_hi - y_lo, facecolor=TM_TRACK_FILL, edgecolor=TM_TRACK_EDGE, lw=0.75, zorder=2))
    ax_bg.scatter([gx + 0.5 * gw, gx + 0.5 * gw], [y_hi, y_lo], s=22, facecolor=TM_TRACK_EDGE, edgecolor=WHITE, lw=0.6, zorder=3)
    lum_txt = "Luminal (+z)" if full_labels else "Luminal"
    core_txt = "TM core (30 \u00c5)" if full_labels else "TM core"
    cyto_txt = "Cytosolic (-z)" if full_labels else "Cytosolic"
    ax_bg.text(0.015, (y_hi + 0.94) * 0.5, lum_txt, fontsize=6.3, color=MUTED, ha="right", va="center", rotation=90)
    ax_bg.text(0.015, y_mid, core_txt, fontsize=6.3, color=TM_TRACK_EDGE, fontweight="bold", ha="right", va="center", rotation=90)
    ax_bg.text(0.015, y_lo * 0.52, cyto_txt, fontsize=6.3, color=MUTED, ha="right", va="center", rotation=90)


def draw_tm_domain_track(ax, spans, y_lo, y_hi, x_start=1, x_end=None):

    if x_end is None:
        x_end = max(s[1] for s in spans)
    y_mid = 0.5 * (y_lo + y_hi)
    ax.plot([x_start, x_end], [y_mid, y_mid], color=SLATE_LINE, lw=0.9, zorder=3)
    for ti, (c0, c1) in enumerate(spans, 1):
        for cx in (c0, c1):
            ax.plot([cx, cx], [ax.get_ylim()[0], y_lo], color=SLATE_FAINT, lw=0.6, ls=":", zorder=1)
        ax.add_patch(Rectangle((c0, y_lo), c1 - c0, y_hi - y_lo, facecolor=TM_TRACK_FILL, edgecolor=TM_TRACK_EDGE, lw=0.75, zorder=4))
        ax.text(0.5 * (c0 + c1), y_mid, f"TM{ti}", fontsize=6.1, fontweight="bold", color="#0F2C59", ha="center", va="center", zorder=5)


def draw_ph_window(ax, y_bracket=None, tick_h=0.14, label=None):

    ax.axvspan(5.5, 7.25, facecolor=PH_WIN_FILL, alpha=0.60, edgecolor="none", zorder=0)
    for xph in (5.5, 7.25):
        ax.axvline(xph, color=PH_WIN_LINE, lw=0.8, ls=(0, (3.5, 2)), zorder=1)
    if y_bracket is not None:
        ax.plot([5.5, 7.25], [y_bracket, y_bracket], color=PH_WIN_LINE, lw=0.95, zorder=4)
        ax.plot([5.5, 5.5], [y_bracket - tick_h, y_bracket], color=PH_WIN_LINE, lw=0.95, zorder=4)
        ax.plot([7.25, 7.25], [y_bracket - tick_h, y_bracket], color=PH_WIN_LINE, lw=0.95, zorder=4)
        if label:
            ax.text(6.375, y_bracket - 0.55 * tick_h, label, fontsize=6.1, color=CB_PURPLE, fontweight="bold", ha="center", va="top", zorder=5)


def draw_burnin_zone(ax, label_y=None):

    ax.axvspan(0.0, 20.0, facecolor="#F8FAFC", edgecolor=SLATE_FAINT, hatch="///", lw=0.0, zorder=0)
    ax.axvline(20.0, color=MUTED, lw=0.9, ls="--", zorder=2)
    if label_y is not None:
        ax.text(10.0, label_y, "Burn-in\n0-20 ns", fontsize=5.8, color=MUTED, ha="center", va="top",
                bbox=dict(facecolor=WHITE, edgecolor=SLATE_FAINT, lw=0.5, pad=1.8), zorder=4)


def draw_span_bracket(ax, x0, x1, y_bar, tick_h, label):

    for xv in (x0, x1):
        ax.axvline(xv, color=SLATE_LINE, lw=0.8, ls=(0, (3.5, 2)), zorder=1)
    ax.plot([x0, x1], [y_bar, y_bar], color=MUTED, lw=0.9, zorder=3)
    ax.plot([x0, x0], [y_bar, y_bar + tick_h], color=MUTED, lw=0.9, zorder=3)
    ax.plot([x1, x1], [y_bar, y_bar + tick_h], color=MUTED, lw=0.9, zorder=3)
    ax.text(0.5 * (x0 + x1), y_bar + 0.5 * tick_h, label, fontsize=5.7, color=MUTED, fontweight="bold",
            ha="center", va="bottom" if tick_h > 0 else "top",
            bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.88, pad=0.6), zorder=4)


def build_fig1(spec, fc_sum, fc_curve, cal, rmsd_info):
    fig = plt.figure(figsize=(7.2, 6.65))
    y_top0, y_top1 = 0.505, 0.915
    ax_a_bg = fig.add_axes([0.055, y_top0, 0.615, y_top1 - y_top0])
    ax_a_bg.set_xlim(0, 1)
    ax_a_bg.set_ylim(0, 1)
    ax_a_bg.axis("off")

    y_hi = 1.0 - float(cal["y_hi_15A_frac"])
    y_lo = 1.0 - float(cal["y_lo_minus15A_frac"])
    draw_bilayer_gauge(ax_a_bg, y_lo, y_hi, full_labels=True)

    sub_w = 0.145
    halo = dict(facecolor=WHITE, edgecolor="none", alpha=0.82, pad=0.6)
    for k, iso in enumerate(ISO_ORDER):
        x0 = 0.08 + k * 0.148
        ax_i = fig.add_axes([x0, y_top0, sub_w, y_top1 - y_top0], frameon=False)
        ax_i.patch.set_alpha(0.0)
        img = crop_horiz(mpimg.imread(os.path.join(REND, f"Fig1a_{iso}.png")), pad=24)
        rgba = np.ones((img.shape[0], img.shape[1], 4), dtype=float)
        rgba[:, :, :3] = img[:, :, :3]
        rgba[np.all(img[:, :, :3] > 0.985, axis=2), 3] = 0.0
        ax_i.imshow(rgba, aspect="auto", extent=[0, 1, 0, 1], zorder=3)
        ax_i.set_xlim(0, 1)
        ax_i.set_ylim(0, 1)
        ax_i.axis("off")

        fc_iso = fc_sum[(fc_sum.iso == iso) & (fc_sum.pKa_source == "PROPKA")].set_index("part")
        qlum55 = fc_iso.loc["luminal face", "charge_pH_5.5"]
        qlum72 = fc_iso.loc["luminal face", "charge_pH_7.25"]
        qcyto72 = fc_iso.loc["cytosolic face", "charge_pH_7.25"]
        ax_i.text(0.5, 1.075, iso, fontsize=7.8, fontweight="bold", color=ISO_COL[iso], ha="center", va="bottom")
        ax_i.text(0.5, 1.01, f"lum {qlum55:+.2f} \u2192 {qlum72:+.2f}", fontsize=5.8, color=INK, ha="center", va="bottom")
        ax_i.text(0.5, -0.035, f"cyto {qcyto72:+.2f} e", fontsize=6.1, fontweight="bold" if iso == "SYNGR3" else "normal",
                  color=CB_BLUE if qcyto72 > 4 else INK, ha="center", va="top")
        if iso == "SYNGR1":
            ax_i.text(0.46, 0.30, "His25", fontsize=5.8, color=CB_PURPLE, fontweight="bold", ha="center", bbox=halo, zorder=5)
        elif iso == "SYNGR2":
            ax_i.text(0.55, 0.85, "His52", fontsize=5.8, color=CB_PURPLE, fontweight="bold", ha="center", bbox=halo, zorder=5)
        elif iso == "SYNGR4":
            ax_i.text(0.52, 0.85, "His56, His130", fontsize=5.6, color=CB_PURPLE, fontweight="bold", ha="center", bbox=halo, zorder=5)
            ax_i.text(0.62, 0.16, "His2", fontsize=5.6, color=CB_PURPLE, fontweight="bold", ha="center", bbox=halo, zorder=5)

    leg_handles_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_BLUE, markersize=4.8, label="Lys / Arg (+)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_RED, markersize=4.8, label="Asp / Glu (-)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_PURPLE, markersize=5.2, label="His (titrating)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_OCHRE, markersize=4.8, label="Luminal Cys-Cys"),
    ]
    ax_a_bg.legend(handles=leg_handles_a, loc="lower center", bbox_to_anchor=(0.52, -0.13), ncol=4,
                   fontsize=6.2, handletextpad=0.25, columnspacing=0.85)

    ax_b = fig.add_axes([0.70, y_top0, 0.27, y_top1 - y_top0 + 0.02])
    img_b = crop_horiz(mpimg.imread(os.path.join(REND, "Fig1b_4way_superposition.png")), pad=20)
    ax_b.imshow(img_b)
    ax_b.axis("off")
    rms_vals = [v["rmsd_A"] for v in rmsd_info["pairwise_tm_ca_rmsd_A"].values()]
    ax_b.text(0.5, -0.03, f"4-TM C\u03b1 RMSD {min(rms_vals):.2f}-{max(rms_vals):.2f} \u00c5",
              transform=ax_b.transAxes, fontsize=6.6, color=INK, ha="center", va="top")

    ax_c = fig.add_axes([0.085, 0.08, 0.395, 0.325])
    ax_c.set_xlim(4.0, 8.0)
    ax_c.set_ylim(-3.6, 2.05)
    draw_ph_window(ax_c, y_bracket=1.88, tick_h=0.16, label="Vesicular pH 5.5-7.25")
    ax_c.axhline(0.0, color=INK, lw=0.75, ls=(0, (3, 2)), zorder=1)
    lum_c = fc_curve[(fc_curve.part == "luminal face") & (fc_curve.pKa_source == "PROPKA")]
    for iso in ISO_ORDER:
        sub = lum_c[lum_c.iso == iso].sort_values("pH")
        ax_c.plot(sub["pH"], sub["charge"], color=ISO_COL[iso], ls=ISO_LS[iso], lw=1.6, label=iso, zorder=3)
        for ph_pt in (5.5, 7.25):
            yv = float(sub[np.isclose(sub["pH"], ph_pt)]["charge"].iloc[0])
            ax_c.scatter([ph_pt], [yv], color=ISO_COL[iso], marker=ISO_MARK[iso], s=22, edgecolor=WHITE, lw=0.5, zorder=4)
    ax_c.set_xlabel("Luminal pH")
    ax_c.set_ylabel("Luminal face net charge (e)")
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c.legend(loc="lower left", ncol=2, fontsize=6.5, columnspacing=0.8)

    ax_d = fig.add_axes([0.565, 0.08, 0.405, 0.305])
    parts_d = ["luminal face", "cytosolic face", "cytosolic C-terminal tail", "whole protein"]
    x_labels_d = ["Luminal\nface", "Cytosolic\nface", "C-terminal\ntail", "Whole\nprotein"]
    x_base = np.arange(len(parts_d))
    bw = 0.185
    ax_d.axhline(0.0, color=INK, lw=0.75, zorder=1)
    pk_sum = fc_sum[fc_sum.pKa_source == "PROPKA"]
    for k, iso in enumerate(ISO_ORDER):
        offs = (k - 1.5) * bw
        sub = pk_sum[pk_sum.iso == iso].set_index("part")
        vals72 = [float(sub.loc[p, "charge_pH_7.25"]) for p in parts_d]
        vals55 = [float(sub.loc[p, "charge_pH_5.5"]) for p in parts_d]
        ax_d.bar(x_base + offs, vals72, width=bw * 0.90, color=ISO_COL[iso], edgecolor=INK, lw=0.5, label=f"{iso} (pH 7.25)", zorder=3)
        ax_d.scatter(x_base + offs, vals55, marker="o", s=11, facecolor=WHITE, edgecolor=INK, lw=0.65, zorder=4,
                     label="pH 5.5" if k == 0 else None)
    ax_d.set_xticks(x_base)
    ax_d.set_xticklabels(x_labels_d, fontsize=6.9)
    ax_d.set_ylabel("Net charge (e)")
    ax_d.set_ylim(-10.2, 8.8)
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=5.8, ncol=3, columnspacing=0.55, handletextpad=0.3)

    fig_letter(fig, 0.014, 0.976, "a")
    fig_letter(fig, 0.682, 0.976, "b")
    fig_letter(fig, 0.014, 0.435, "c")
    fig_letter(fig, 0.498, 0.435, "d")
    save_clean(fig, "Fig1_architecture_and_side_charge")


def build_fig2(p2_sum, p2_build):
    fig = plt.figure(figsize=(7.2, 6.3))
    for k, (iso, sub_lbl) in enumerate((("SYNGR1", "SYNGR1 (1-177, cyto +2.02 e)"), ("SYNGR3", "SYNGR3 (1-175, cyto +7.01 e)"))):
        ax_m = fig.add_axes([0.04 + k * 0.48, 0.50, 0.45, 0.445])
        img = crop_horiz(mpimg.imread(os.path.join(REND, f"Fig2a_{iso}_eq_bilayer.png")), pad=14)
        ax_m.imshow(img)
        ax_m.axis("off")
        ax_m.text(0.5, 1.01, sub_lbl, transform=ax_m.transAxes, fontsize=7.6, fontweight="bold",
                  color=ISO_COL[iso], ha="center", va="bottom")
        ax_m.text(0.01, 0.91, "Luminal leaflet", transform=ax_m.transAxes, fontsize=6.2, color=MUTED, ha="left",
                  bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.82, pad=0.5))
        ax_m.text(0.01, 0.06, "Cytosolic leaflet", transform=ax_m.transAxes, fontsize=6.2, color=MUTED, ha="left",
                  bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.82, pad=0.5))

    leg_m = [
        Patch(facecolor=CB_BLUE, edgecolor=INK, lw=0.4, label="Cytosolic Lys / Arg"),
        Patch(facecolor=CB_RED, edgecolor=INK, lw=0.4, label="Contacting SOPS (-1)"),
        Patch(facecolor=CB_PURPLE, edgecolor=INK, lw=0.4, label="Contacting SAPI / His25"),
        Line2D([0], [0], color=INK, lw=1.1, ls="--", label="Cytosolic H-bonds (\u22643.5 \u00c5)"),
    ]
    fig.legend(handles=leg_m, loc="upper center", bbox_to_anchor=(0.51, 0.505), ncol=4, fontsize=6.3, frameon=False)

    ax_b = fig.add_axes([0.085, 0.085, 0.285, 0.34])
    cats_b = [("cytosolic", "SOPS", "Cyto\nSOPS"), ("cytosolic", "ANIONIC", "Cyto\nAnionic"),
              ("luminal", "SOPS", "Lum\nSOPS"), ("luminal", "ANIONIC", "Lum\nAnionic")]
    xb = np.arange(len(cats_b))
    bw = 0.34
    for k, iso in enumerate(("SYNGR1", "SYNGR3")):
        off = (k - 0.5) * bw
        means, sds = [], []
        for face, lip, _ in cats_b:
            r = p2_sum[(p2_sum.iso == iso) & (p2_sum.face == face) & (p2_sum.lipid == lip)].iloc[0]
            means.append(float(r.hbonds_mean))
            sds.append(float(r.hbonds_sd))
        ax_b.bar(xb + off, means, width=bw * 0.88, color=ISO_COL[iso], edgecolor=INK, lw=0.55,
                 alpha=0.88, yerr=sds, capsize=2.2, error_kw=dict(lw=0.7, ecolor=INK), label=iso, zorder=3)
        for ci, (face, lip, _) in enumerate(cats_b):
            pts = p2_build[(p2_build.iso == iso) & (p2_build.face == face) & (p2_build.lipid == lip)]["hbonds"].to_numpy()
            jit = np.linspace(-0.05, 0.05, len(pts))
            ax_b.scatter(np.full(len(pts), xb[ci] + off) + jit, pts, s=16, facecolor=WHITE, edgecolor=INK, lw=0.7, zorder=4)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[2] for c in cats_b], fontsize=6.7)
    ax_b.set_ylabel("Protein-lipid H-bonds")
    ax_b.set_ylim(0, 6.6)
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_b.legend(loc="upper right", fontsize=6.5)

    ax_c = fig.add_axes([0.445, 0.085, 0.235, 0.34])
    cats_c = [("cytosolic", "SOPS", "Cyto\nSOPS"), ("cytosolic", "ANIONIC", "Cyto\nAnionic"), ("luminal", "SOPS", "Lum\nSOPS")]
    xc = np.arange(len(cats_c))
    for k, iso in enumerate(("SYNGR1", "SYNGR3")):
        off = (k - 0.5) * 0.28
        for ci, (face, lip, _) in enumerate(cats_c):
            sub = p2_build[(p2_build.iso == iso) & (p2_build.face == face) & (p2_build.lipid == lip)]
            ratios = [float(r.hbonds) / float(r.lipids_in_contact) for r in sub.itertuples() if float(r.lipids_in_contact) > 0.05]
            jit = np.linspace(-0.04, 0.04, len(ratios)) if len(ratios) > 1 else np.array([0.0])
            ax_c.scatter(np.full(len(ratios), xc[ci] + off) + jit, ratios, s=26, marker=ISO_MARK[iso],
                         facecolor=ISO_COL[iso], edgecolor=INK, lw=0.6, zorder=4, label=iso if ci == 0 else None)
            if ratios:
                ax_c.hlines(np.mean(ratios), xc[ci] + off - 0.10, xc[ci] + off + 0.10, colors=INK, lw=1.1, zorder=5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[2] for c in cats_c], fontsize=6.7)
    ax_c.set_ylabel("H-bonds per contacting lipid")
    ax_c.set_ylim(0, 2.75)
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    ax_d = fig.add_axes([0.75, 0.085, 0.22, 0.34])
    lips_d = ["CHL1", "POPC", "POPE", "SOPS", "ANIONIC"]
    yd = np.arange(len(lips_d))[::-1]
    bh = 0.34
    for k, iso in enumerate(("SYNGR1", "SYNGR3")):
        off = (0.5 - k) * bh
        sub = p2_sum[(p2_sum.iso == iso) & (p2_sum.face == "cytosolic")].set_index("lipid")
        t_m = [float(sub.loc[l, "tau_survival_ns_mean"]) for l in lips_d]
        t_s = [float(sub.loc[l, "tau_survival_ns_sd"]) for l in lips_d]
        ax_d.barh(yd + off, t_m, height=bh * 0.88, color=ISO_COL[iso], edgecolor=INK, lw=0.5,
                  xerr=t_s, capsize=2.0, error_kw=dict(lw=0.65, ecolor=INK), label=iso, zorder=3)
    ax_d.axvline(40.4, color=MUTED, lw=0.75, ls=":", zorder=2)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(["CHL1", "POPC", "POPE", "SOPS", "Anionic"], fontsize=6.8)
    ax_d.set_xlabel("Cytosolic \u03c4 survival (ns)")
    ax_d.set_xlim(0, 52)
    ax_d.grid(axis="x", color=GRID, lw=0.5, zorder=0)

    fig_letter(fig, 0.014, 0.975, "a")
    fig_letter(fig, 0.014, 0.455, "b")
    fig_letter(fig, 0.382, 0.455, "c")
    fig_letter(fig, 0.692, 0.455, "d")
    save_clean(fig, "Fig2_md_bilayer_coordination")


def build_fig3_md_shell(p2_sum, p2_build, p2_geom_build, p2_geom_sum, p2_ts):

    fig = plt.figure(figsize=(7.2, 5.95))


    ax_a = fig.add_axes([0.085, 0.565, 0.415, 0.355])
    species = ["CHL1", "POPE", "POPC", "SOPS", "PSM", "SAPI"]
    n_leaf_map = {"CHL1": 60.0, "POPE": 30.0, "POPC": 26.0, "SOPS": 9.0, "PSM": 6.0, "SAPI": 2.0}
    xa = np.arange(len(species))
    bw = 0.34
    ax_a.axhline(1.0, color=INK, lw=0.75, ls=(0, (3, 2)), zorder=1)
    tot_build = p2_build[(p2_build.face == "cytosolic") & (p2_build.lipid == "ALL_LIPIDS")].set_index(["iso", "build"])["lipids_in_contact"]
    for k, iso in enumerate(("SYNGR1", "SYNGR3")):
        off = (k - 0.5) * bw
        means, sds = [], []
        for si, sp in enumerate(species):
            bulk_f = n_leaf_map[sp] / 133.0
            sub = p2_build[(p2_build.iso == iso) & (p2_build.face == "cytosolic") & (p2_build.lipid == sp)]
            enr = [float(r.lipids_in_contact) / float(tot_build.loc[(iso, r.build)]) / bulk_f for r in sub.itertuples()]
            means.append(float(np.mean(enr)))
            sds.append(float(np.std(enr, ddof=1)))
            jit = np.linspace(-0.045, 0.045, len(enr))
            ax_a.scatter(np.full(len(enr), xa[si] + off) + jit, enr, s=14, facecolor=WHITE, edgecolor=INK, lw=0.65, zorder=4)
        ax_a.bar(xa + off, means, width=bw * 0.88, color=ISO_COL[iso], edgecolor=INK, lw=0.55,
                 alpha=0.88, yerr=sds, capsize=2.0, error_kw=dict(lw=0.65, ecolor=INK), label=iso, zorder=3)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["CHL1\n(45.1%)", "POPE\n(22.6%)", "POPC\n(19.5%)", "SOPS\n(6.8%)", "PSM\n(4.5%)", "SAPI\n(1.5%)"], fontsize=6.4)
    ax_a.set_ylabel("Cytosolic shell / bulk ratio")
    ax_a.set_ylim(0, 4.75)
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_a.legend(loc="upper left", fontsize=6.5)


    ax_b = fig.add_axes([0.585, 0.565, 0.38, 0.355])
    sops_cyto = p2_build[(p2_build.face == "cytosolic") & (p2_build.lipid == "SOPS")].copy()
    lbl_pos = {
        ("SYNGR1", "A"): (0.6, -0.32),
        ("SYNGR1", "B"): (0.6, 0.14),
        ("SYNGR1", "C"): (-1.2, 0.25),
        ("SYNGR3", "A"): (0.6, 0.14),
        ("SYNGR3", "B"): (0.6, -0.32),
        ("SYNGR3", "C"): (0.6, -0.30),
    }
    for r in sops_cyto.itertuples():
        sz = 34.0 + 30.0 * float(r.lipids_in_contact)
        ax_b.scatter([r.start_min_xy_A], [r.hbonds], s=sz, marker=ISO_MARK[r.iso],
                     facecolor=ISO_COL[r.iso], edgecolor=INK, lw=0.7, zorder=4)
        dx, dy = lbl_pos.get((r.iso, r.build), (0.5, 0.12))
        ha = "right" if dx < 0 else "left"
        ax_b.text(float(r.start_min_xy_A) + dx, float(r.hbonds) + dy,
                  f"{r.iso}-{r.build}\n({r.lipids_in_contact:.2f} SOPS)",
                  fontsize=5.9, color=ISO_COL[r.iso], fontweight="bold", ha=ha, va="center", zorder=5)
    ax_b.set_xlim(9.5, 30.2)
    ax_b.set_ylim(-0.45, 5.15)
    ax_b.set_xlabel("Initial nearest cytosolic SOPS xy distance (\u00c5)")
    ax_b.set_ylabel("Post-burn cytosolic SOPS H-bonds")
    ax_b.grid(color=GRID, lw=0.5, zorder=0)


    ax_c = fig.add_axes([0.085, 0.095, 0.415, 0.355])
    draw_burnin_zone(ax_c, label_y=1.05)
    for iso in ("SYNGR1", "SYNGR3"):
        piv = p2_ts[p2_ts.iso == iso].pivot(index="time_ns", columns="build", values="tm_rmsd_A").sort_index()
        t_ns = piv.index.to_numpy()
        mu = piv.mean(axis=1).rolling(5, min_periods=1, center=True).mean().to_numpy()
        lo = piv.min(axis=1).rolling(5, min_periods=1, center=True).mean().to_numpy()
        hi = piv.max(axis=1).rolling(5, min_periods=1, center=True).mean().to_numpy()
        ax_c.fill_between(t_ns, lo, hi, color=ISO_COL[iso], alpha=0.18, edgecolor="none", zorder=2)
        ax_c.plot(t_ns, mu, color=ISO_COL[iso], lw=1.35, label=f"{iso} (3 builds)", zorder=3)
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0.25, 1.12)
    ax_c.set_xlabel("Simulation time (ns)")
    ax_c.set_ylabel("4-TM core C\u03b1 RMSD (\u00c5)")
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c.legend(loc="lower right", fontsize=6.4)


    ax_d = fig.add_axes([0.585, 0.095, 0.38, 0.355])
    cols_d = [("tm1_tilt_deg", "TM1"), ("tm2_tilt_deg", "TM2"), ("tm3_tilt_deg", "TM3"),
              ("tm4_tilt_deg", "TM4"), ("bundle_tilt_deg", "Bundle")]
    xd = np.arange(len(cols_d))
    bw = 0.34
    for k, iso in enumerate(("SYNGR1", "SYNGR3")):
        off = (k - 0.5) * bw
        sub = p2_geom_build[p2_geom_build.iso == iso]
        means = [float(sub[c[0]].mean()) for c in cols_d]
        sds = [float(sub[c[0]].std(ddof=1)) for c in cols_d]
        ax_d.bar(xd + off, means, width=bw * 0.88, color=ISO_COL[iso], edgecolor=INK, lw=0.55,
                 alpha=0.88, yerr=sds, capsize=2.0, error_kw=dict(lw=0.65, ecolor=INK), label=iso, zorder=3)
        for ci, (col_nm, _) in enumerate(cols_d):
            pts = sub[col_nm].to_numpy()
            jit = np.linspace(-0.045, 0.045, len(pts))
            ax_d.scatter(np.full(len(pts), xd[ci] + off) + jit, pts, s=14, facecolor=WHITE, edgecolor=INK, lw=0.65, zorder=4)
    g1 = p2_geom_sum[p2_geom_sum.iso == "SYNGR1"].iloc[0]
    g3 = p2_geom_sum[p2_geom_sum.iso == "SYNGR3"].iloc[0]
    pp1_sd = float(p2_geom_build[p2_geom_build.iso == "SYNGR1"]["bilayer_P_P_thickness_A"].std(ddof=1))
    pp3_sd = float(p2_geom_build[p2_geom_build.iso == "SYNGR3"]["bilayer_P_P_thickness_A"].std(ddof=1))
    ax_d.text(0.98, 0.96,
              f"Bilayer P-P: SYNGR1 {g1.bilayer_P_P_thickness_A_mean:.2f}\u00b1{pp1_sd:.2f} \u00c5\n"
              f"SYNGR3 {g3.bilayer_P_P_thickness_A_mean:.2f}\u00b1{pp3_sd:.2f} \u00c5",
              transform=ax_d.transAxes, fontsize=5.9, color=INK, ha="right", va="top")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([c[1] for c in cols_d], fontsize=6.9)
    ax_d.set_ylabel("Helix tilt to bilayer normal (deg)")
    ax_d.set_ylim(0, float(p2_geom_build[[c[0] for c in cols_d]].to_numpy().max()) * 1.24)
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    fig_letter(fig, 0.014, 0.968, "a")
    fig_letter(fig, 0.512, 0.968, "b")
    fig_letter(fig, 0.014, 0.488, "c")
    fig_letter(fig, 0.512, 0.488, "d")
    save_clean(fig, "Fig3_md_lipid_shell_and_stability")


def build_fig4_orthologs(orth_per_sp, orth_sum, prof_df, aa_corr, spec):
    fig = plt.figure(figsize=(7.2, 6.8))

    ax_a = fig.add_axes([0.085, 0.68, 0.43, 0.275])
    qc = orth_per_sp[orth_per_sp.qc_one2one].copy()
    comps = [("lum_q_pH7.25", "Luminal\nface"), ("cyto_q_pH7.25", "Cytosolic\nface"), ("tail_q_pH7.25", "C-terminal\ntail")]
    xa = np.arange(len(comps))
    bw = 0.18
    ax_a.axhline(0.0, color=INK, lw=0.75, ls=(0, (3, 2)), zorder=1)
    for k, iso in enumerate(ISO_ORDER):
        off = (k - 1.5) * bw
        sub = qc[qc.iso == iso]
        data_boxes = [sub[c[0]].to_numpy() for c in comps]
        ax_a.boxplot(
            data_boxes, positions=xa + off, widths=bw * 0.78, patch_artist=True,
            showfliers=False, medianprops=dict(color=WHITE, lw=1.1),
            boxprops=dict(facecolor=ISO_COL[iso], edgecolor=INK, lw=0.55),
            whiskerprops=dict(color=INK, lw=0.55), capprops=dict(color=INK, lw=0.55), zorder=3,
        )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([c[1] for c in comps], fontsize=7.1)
    ax_a.set_ylabel("Ortholog charge at pH 7.25 (e)")
    ax_a.set_ylim(-11.5, 10.5)
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    leg_iso = [Patch(facecolor=ISO_COL[i], edgecolor=INK, lw=0.5, label=f"{i} (n={int((qc.iso == i).sum())})") for i in ISO_ORDER]
    ax_a.legend(handles=leg_iso, loc="upper right", fontsize=6.0, ncol=2, columnspacing=0.6)

    ax_b = fig.add_axes([0.59, 0.68, 0.375, 0.255])
    qc_sum = orth_sum[orth_sum.subset == "one2one_qc80"].set_index("iso")
    yb = np.arange(len(ISO_ORDER))[::-1]
    bh = 0.34
    his_pct = [float(qc_sum.loc[i, "lum_any_his_pct"]) for i in ISO_ORDER]
    ss_pct = [float(qc_sum.loc[i, "disulfide_CC_pct"]) for i in ISO_ORDER]
    ax_b.barh(yb + bh * 0.5, his_pct, height=bh * 0.88, color=CB_PURPLE, edgecolor=INK, lw=0.55, label="\u22651 luminal His", zorder=3)
    ax_b.barh(yb - bh * 0.5, ss_pct, height=bh * 0.88, color=CB_OCHRE, edgecolor=INK, lw=0.55, label="Luminal Cys-Cys", zorder=3)
    for yi, hp in zip(yb, his_pct):
        ax_b.text(hp + 1.8, yi + bh * 0.5, f"{hp:.1f}%", va="center", ha="left", fontsize=6.2, color=INK)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(list(ISO_ORDER), fontsize=7.2, fontweight="bold")
    ax_b.set_xlim(0, 118)
    ax_b.set_xlabel("One-to-one orthologs (%)")
    ax_b.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.2, columnspacing=0.8)

    ax_c = fig.add_axes([0.085, 0.38, 0.88, 0.22])
    ax_c.set_xlim(1, int(prof_df["msa_col"].max()))
    ax_c.set_ylim(0.0, 1.18)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cols = prof_df["msa_col"].to_numpy()
    s1_tm = spec["isoforms"]["SYNGR1"]["tm_core_spans"]
    tm_col_spans = []
    for a_res, b_res in s1_tm:
        sub_m = prof_df[(prof_df["SYNGR1_resi"] >= a_res) & (prof_df["SYNGR1_resi"] <= b_res)]
        if not sub_m.empty:
            tm_col_spans.append((int(sub_m["msa_col"].min()), int(sub_m["msa_col"].max())))
    t_start_col = int(prof_df[prof_df["SYNGR1_resi"] == spec["isoforms"]["SYNGR1"]["tail"]["first"]]["msa_col"].iloc[0])
    draw_tm_domain_track(ax_c, tm_col_spans, 1.055, 1.155, x_start=1, x_end=t_start_col - 1)
    ax_c.axvline(t_start_col, color=MUTED, lw=0.8, ls="--", zorder=2)
    ax_c.text(t_start_col + 3, 0.12, "C-terminal tail \u2192", fontsize=6.4, color=MUTED, ha="left")

    for iso in ISO_ORDER:
        yv = prof_df[f"{iso}_conservation"].rolling(5, min_periods=1, center=True).mean()
        ax_c.plot(cols, yv, color=ISO_COL[iso], ls=ISO_LS[iso], lw=1.15, alpha=0.92, label=iso, zorder=3)

    for dc in (59, 68):
        ax_c.axvline(dc, color=CB_OCHRE, lw=0.9, ls=":", zorder=2)
    ax_c.text(63.5, 0.38, "Cys-Cys", fontsize=6.0, color=CB_OCHRE, fontweight="bold", ha="center",
              bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.85, pad=0.4))
    for iso_h, r_h, lbl_h, y_off, ha_h in [
        ("SYNGR1", 25, "S1:H25", 0.24, "center"),
        ("SYNGR2", 52, "S2:H52", 0.27, "right"),
        ("SYNGR4", 56, "S4:H56", 0.15, "center"),
        ("SYNGR4", 130, "S4:H130", 0.26, "center"),
    ]:
        hit = prof_df[prof_df[f"{iso_h}_resi"] == r_h]
        if not hit.empty:
            mc = int(hit["msa_col"].iloc[0])
            ax_c.scatter([mc], [y_off], color=CB_PURPLE, s=18, marker="v", zorder=5)
            ax_c.text(mc, y_off - 0.04, lbl_h, fontsize=5.7, color=CB_PURPLE, ha=ha_h, va="top")

    ax_c.set_xlabel("4-paralog alignment column")
    ax_c.set_ylabel("Site conservation (5-aa window)")
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    ax_d = fig.add_axes([0.085, 0.075, 0.43, 0.23])
    s13 = aa_corr[(aa_corr.pair == "SYNGR1_vs_SYNGR3") & (aa_corr.scope == "all_aligned") & (aa_corr.feature != "Conservation")].copy()
    s13["abund"] = 0.5 * (s13["mean_pct_a"] + s13["mean_pct_b"])
    lbl_offsets = {
        "K": (-0.36, -0.025), "W": (0.16, 0.012), "E": (0.16, -0.015),
        "S": (-0.34, 0.012), "I": (-0.28, -0.022), "T": (0.16, 0.012),
    }
    for r in s13.itertuples():
        aa = r.feature
        col_pt = CB_PURPLE if aa == "H" else CB_BLUE if aa in ("K", "R") else CB_RED if aa in ("D", "E") else CB_GREY
        ax_d.scatter([r.abund], [r.rho], s=28, facecolor=col_pt, edgecolor=INK, lw=0.55, zorder=4)
        dx, dy = lbl_offsets.get(aa, (0.16, 0.008))
        ax_d.text(r.abund + dx, r.rho + dy, aa, fontsize=6.5, fontweight="bold" if aa in ("H", "K", "R", "D", "E") else "normal",
                  color=col_pt, zorder=5)
    m_fit, b_fit = np.polyfit(s13["abund"], s13["rho"], 1)
    xs = np.linspace(0.5, float(s13["abund"].max()) + 0.5, 100)
    ax_d.plot(xs, m_fit * xs + b_fit, color=MUTED, lw=0.9, ls="--", zorder=2)
    ax_d.text(0.97, 0.06, "Abundance confound:\nSpearman r = 0.68 (p = 0.0011)", transform=ax_d.transAxes,
              fontsize=6.3, color=INK, ha="right", va="bottom")
    ax_d.set_xlabel("Mean ortholog frequency (%)")
    ax_d.set_ylabel("SYNGR1 vs SYNGR3 Spearman \u03c1")
    ax_d.set_ylim(0.05, 0.76)
    ax_d.grid(color=GRID, lw=0.5, zorder=0)

    ax_e = fig.add_axes([0.59, 0.075, 0.375, 0.23])
    pairs_e = ["SYNGR1_vs_SYNGR3", "SYNGR1_vs_SYNGR2", "SYNGR2_vs_SYNGR3", "SYNGR1_vs_SYNGR4", "SYNGR2_vs_SYNGR4", "SYNGR3_vs_SYNGR4"]
    lbls_e = ["S1-S3", "S1-S2", "S2-S3", "S1-S4", "S2-S4", "S3-S4"]
    xe = np.arange(len(pairs_e))
    core_c = aa_corr[(aa_corr.scope == "structured_core") & (aa_corr.feature == "Conservation")].set_index("pair")
    tail_c = aa_corr[(aa_corr.scope == "cytosolic_tail") & (aa_corr.feature == "Conservation")].set_index("pair")
    ax_e.bar(xe - 0.17, [float(core_c.loc[p, "rho"]) for p in pairs_e], width=0.32, color=CB_BLUE, edgecolor=INK, lw=0.5, label="Structured core", zorder=3)
    ax_e.bar(xe + 0.17, [float(tail_c.loc[p, "rho"]) for p in pairs_e], width=0.32, color=CB_PALE, edgecolor=INK, lw=0.5, hatch="///", label="C-terminal tail", zorder=3)
    ax_e.axhline(0.0, color=INK, lw=0.65)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(lbls_e, fontsize=6.7)
    ax_e.set_ylabel("Conservation Spearman \u03c1")
    ax_e.set_ylim(-0.25, 0.95)
    ax_e.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_e.legend(loc="upper right", fontsize=6.2)

    fig_letter(fig, 0.014, 0.976, "a")
    fig_letter(fig, 0.525, 0.976, "b")
    fig_letter(fig, 0.014, 0.635, "c")
    fig_letter(fig, 0.014, 0.325, "d")
    fig_letter(fig, 0.525, 0.325, "e")
    save_clean(fig, "Fig5_ortholog_side_conservation")


def build_fig5_variants(cv_sum, gn_sum, var_rec, cal):
    fig = plt.figure(figsize=(7.2, 6.4))

    y_top0, y_top1 = 0.51, 0.94
    ax_bg = fig.add_axes([0.055, y_top0, 0.91, y_top1 - y_top0])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    y_hi = 1.0 - float(cal["y_hi_15A_frac"])
    y_lo = 1.0 - float(cal["y_lo_minus15A_frac"])
    draw_bilayer_gauge(ax_bg, y_lo, y_hi, full_labels=False)

    cv_whole = cv_sum[cv_sum.part == "whole protein"].set_index("iso")
    for k, iso in enumerate(ISO_ORDER):
        x0 = 0.085 + k * 0.222
        ax_i = fig.add_axes([x0, y_top0, 0.205, y_top1 - y_top0], frameon=False)
        img = crop_horiz(mpimg.imread(os.path.join(REND, f"Fig4a_{iso}.png")), pad=26)
        rgba = np.ones((img.shape[0], img.shape[1], 4), dtype=float)
        rgba[:, :, :3] = img[:, :, :3]
        rgba[np.all(img[:, :, :3] > 0.985, axis=2), 3] = 0.0
        ax_i.imshow(rgba, aspect="auto", extent=[0, 1, 0, 1], zorder=3)
        ax_i.set_xlim(0, 1)
        ax_i.set_ylim(0, 1)
        ax_i.axis("off")
        n_m = int(cv_whole.loc[iso, "clinvar_missense"])
        n_c = int(cv_whole.loc[iso, "charge_changing_formal"])
        n_am = int(cv_whole.loc[iso, "alphamissense_likely_pathogenic"])
        ax_i.text(0.5, 1.015, f"{iso} (n={n_m} missense)", fontsize=7.5, fontweight="bold", color=ISO_COL[iso], ha="center", va="bottom")
        ax_i.text(0.5, -0.025, f"{n_c} |\u0394q|\u22651, {n_am} AM pathogenic", fontsize=6.0, color=INK, ha="center", va="top")

    leg_cv = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_BLUE, markersize=5.2, label="\u0394q = +1 (charge gain)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_RED, markersize=5.2, label="\u0394q = -1 (charge loss)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_PURPLE, markersize=5.2, label="|\u0394q| = 2 or His switch"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CB_GREY, markersize=4.6, label="\u0394q = 0 (large = AM pathogenic)"),
    ]
    ax_bg.legend(handles=leg_cv, loc="lower center", bbox_to_anchor=(0.51, -0.115), ncol=4, fontsize=6.2, columnspacing=0.8)

    ax_b = fig.add_axes([0.08, 0.085, 0.255, 0.335])
    cv_all = cv_sum[(cv_sum.iso == "ALL_SYNGR1_4") & (cv_sum.part != "whole protein")].set_index("part")
    parts_b = ["luminal face", "cytosolic face", "cytosolic C-terminal tail"]
    xb = np.arange(len(parts_b))
    c_zero = [int(cv_all.loc[p, "charge_preserving"]) for p in parts_b]
    c_pos = [int(cv_all.loc[p, "charge_gaining_pos1"]) for p in parts_b]
    c_neg = [int(cv_all.loc[p, "charge_losing_neg1"]) for p in parts_b]
    c_rev = [int(cv_all.loc[p, "charge_reversing_abs2"]) + int(cv_all.loc[p, "histidine_pH_switch"]) for p in parts_b]
    b1 = np.array(c_zero)
    b2 = b1 + np.array(c_pos)
    b3 = b2 + np.array(c_neg)
    ax_b.bar(xb, c_zero, width=0.54, color=CB_PALE, edgecolor=INK, lw=0.55, label="\u0394q = 0", zorder=3)
    ax_b.bar(xb, c_pos, width=0.54, bottom=b1, color=CB_BLUE, edgecolor=INK, lw=0.55, label="\u0394q = +1", zorder=3)
    ax_b.bar(xb, c_neg, width=0.54, bottom=b2, color=CB_RED, edgecolor=INK, lw=0.55, label="\u0394q = -1", zorder=3)
    ax_b.bar(xb, c_rev, width=0.54, bottom=b3, color=CB_PURPLE, edgecolor=INK, lw=0.55, label="|\u0394q|=2 / His", zorder=3)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Luminal\nface", "Cytosolic\nface", "C-term\ntail"], fontsize=6.8)
    ax_b.set_ylabel("ClinVar missense (0 P/LP)")
    ax_b.set_ylim(0, 56)
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_b.legend(loc="upper right", fontsize=5.9, ncol=2, columnspacing=0.5, handletextpad=0.3)

    ax_c = fig.add_axes([0.41, 0.085, 0.285, 0.335])
    gn_4 = gn_sum[(gn_sum.iso == "ALL_SYNGR1_4") & (gn_sum.scheme == "subregion_4way")].set_index("region")
    regs_c = ["luminal extramembrane", "membrane core", "cytosolic extramembrane", "cytosolic C-terminal tail"]
    xc = np.arange(len(regs_c))
    obs_c = [float(gn_4.loc[r, "charge_changing_pct"]) for r in regs_c]
    exp_c = [float(gn_4.loc[r, "expected_chg_pct_codon_titv2"]) for r in regs_c]
    ax_c.bar(xc - 0.17, obs_c, width=0.32, color=CB_BLUE, edgecolor=INK, lw=0.55, label="Observed gnomAD v4", zorder=3)
    ax_c.bar(xc + 0.17, exp_c, width=0.32, color=HATCH_FILL, edgecolor=INK, lw=0.55, hatch="///", label="Source-codon null (ti/tv=2)", zorder=3)
    for xi, (ov, ev) in enumerate(zip(obs_c, exp_c)):
        ax_c.text(xi, max(ov, ev) + 1.5, f"O/E\n{ov / ev:.2f}", fontsize=5.8, color=INK, ha="center", va="bottom")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["Lum\nloop", "TM\ncore", "Cyto\nloop", "C-term\ntail"], fontsize=6.7)
    ax_c.set_ylabel("Charge-changing missense (%)")
    ax_c.set_ylim(0, 59)
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c.legend(loc="upper right", fontsize=5.9)

    ax_d = fig.add_axes([0.765, 0.085, 0.205, 0.305])
    gc = var_rec["gnomad_v4_gene_constraint"]
    yd = np.arange(len(ISO_ORDER))[::-1]
    ax_d.axvline(1.0, color=INK, lw=0.75, ls=(0, (3, 2)), zorder=1)
    for yi, iso in zip(yd, ISO_ORDER):
        d = gc[iso]
        ax_d.errorbar([d["oe_mis"]], [yi + 0.14], xerr=[[d["oe_mis"] - d["oe_mis_lower"]], [d["oe_mis_upper"] - d["oe_mis"]]],
                      fmt=ISO_MARK[iso], color=ISO_COL[iso], markersize=5.2, lw=1.1, capsize=2.2,
                      label="Missense O/E" if yi == yd[0] else None, zorder=4)
        ax_d.errorbar([d["oe_lof"]], [yi - 0.14], xerr=[[0.0], [d["loeuf"] - d["oe_lof"]]],
                      fmt="o", mfc=WHITE, mec=MUTED, ecolor=MUTED, markersize=4.5, lw=0.9, capsize=2.0,
                      label="pLoF O/E \u2192 LOEUF" if yi == yd[0] else None, zorder=3)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(list(ISO_ORDER), fontsize=7.0, fontweight="bold")
    ax_d.set_xlabel("gnomAD v4 O/E (90% CI)")
    ax_d.set_xlim(0.2, 1.62)
    ax_d.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=5.8, handletextpad=0.3)

    fig_letter(fig, 0.014, 0.975, "a")
    fig_letter(fig, 0.014, 0.450, "b")
    fig_letter(fig, 0.345, 0.450, "c")
    fig_letter(fig, 0.708, 0.450, "d")
    save_clean(fig, "Fig6_variants_by_side_and_charge")


def build_figs1(plddt_df, ppm_df, rmsd_info, spec):

    fig = plt.figure(figsize=(7.2, 5.8))


    ax_a = fig.add_axes([0.085, 0.58, 0.88, 0.35])
    ax_a.set_xlim(1, 236)
    ax_a.set_ylim(20, 111)
    ax_a.set_yticks([20, 40, 60, 80, 100])
    draw_tm_domain_track(ax_a, spec["isoforms"]["SYNGR1"]["tm_core_spans"], 102.5, 109.2, x_start=1, x_end=177)
    ax_a.axhline(90.0, color=MUTED, lw=0.65, ls=":", zorder=1)
    ax_a.axhline(70.0, color=MUTED, lw=0.65, ls="--", zorder=1)
    for iso in ISO_ORDER:
        sub = plddt_df[plddt_df.iso == iso].sort_values("resi")
        ax_a.plot(sub["resi"], sub["plddt"], color=ISO_COL[iso], ls=ISO_LS[iso], lw=1.25, label=iso, zorder=3)
        trim_end = int(spec["isoforms"][iso]["last_res"])
        ax_a.axvline(trim_end, color=ISO_COL[iso], lw=0.7, ls=":", alpha=0.75, zorder=2)
    ax_a.text(179, 92.5, "Core trim\n171-177", fontsize=6.0, color=MUTED, ha="left", va="top")
    ax_a.set_xlabel("Residue number")
    ax_a.set_ylabel("AlphaFold 3 pLDDT")
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_a.legend(loc="lower left", ncol=4, fontsize=6.6)


    ax_b = fig.add_axes([0.085, 0.095, 0.40, 0.37])
    xb = np.arange(len(ISO_ORDER))
    ppm_idx = ppm_df.set_index("iso")
    thick = [float(ppm_idx.loc[i, "hydrophobic_thickness_A"]) for i in ISO_ORDER]
    tsd = [float(ppm_idx.loc[i, "thickness_sd_A"]) for i in ISO_ORDER]
    dg = [abs(float(ppm_idx.loc[i, "transfer_energy_kcal_mol"])) for i in ISO_ORDER]
    tilt = [float(ppm_idx.loc[i, "tilt_deg"]) for i in ISO_ORDER]
    ax_b.bar(xb - 0.17, thick, width=0.32, color=[ISO_COL[i] for i in ISO_ORDER], edgecolor=INK, lw=0.55,
             yerr=tsd, capsize=2.2, error_kw=dict(lw=0.65, ecolor=INK), label="Hydrophobic thickness (\u00c5)", zorder=3)
    ax_b.bar(xb + 0.17, dg, width=0.32, color=HATCH_FILL, edgecolor=INK, lw=0.55, hatch="///",
             label="|\u0394G transfer| (kcal/mol)", zorder=3)
    for xi, tl in enumerate(tilt):
        ax_b.text(xi - 0.17, thick[xi] + tsd[xi] + 1.2, f"{tl:.0f}\u00b0", fontsize=5.9, color=INK, ha="center", va="bottom")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(list(ISO_ORDER), fontsize=7.0, fontweight="bold")
    ax_b.set_ylabel("PPM 2.0 thickness (\u00c5) or |\u0394G|")
    ax_b.set_ylim(0, 72)
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_b.legend(loc="upper left", fontsize=6.1)


    ax_c = fig.add_axes([0.56, 0.095, 0.31, 0.37])
    cax = fig.add_axes([0.885, 0.095, 0.022, 0.37])
    aln_seqs = {}
    cur_k = None
    for ln in open(os.path.join(RES, "syngr_4_isoforms_aligned.fasta")):
        ln = ln.strip()
        if ln.startswith(">"):
            cur_k = ln[1:].split()[0]
            aln_seqs[cur_k] = ""
        elif cur_k:
            aln_seqs[cur_k] += ln

    mat = np.zeros((4, 4), dtype=float)
    pmap = rmsd_info["pairwise_tm_ca_rmsd_A"]
    for i, ia in enumerate(ISO_ORDER):
        for j, ib in enumerate(ISO_ORDER):
            if i == j:
                mat[i, j] = 0.0
            else:
                key = f"{ia}_vs_{ib}" if f"{ia}_vs_{ib}" in pmap else f"{ib}_vs_{ia}"
                mat[i, j] = float(pmap[key]["rmsd_A"])
    im_hm = ax_c.imshow(mat, cmap=CMAP_PUBU, vmin=0.0, vmax=0.60, aspect="auto")
    for i, ia in enumerate(ISO_ORDER):
        for j, ib in enumerate(ISO_ORDER):
            if i == j:
                txt = "0.00 \u00c5\n(100%)"
                col_t = INK
            else:
                sa, sb = aln_seqs[ia], aln_seqs[ib]
                pairs_ab = [(a, b) for a, b in zip(sa, sb) if a != "-" and b != "-"]
                pid = 100.0 * sum(1 for a, b in pairs_ab if a == b) / max(len(pairs_ab), 1)
                txt = f"{mat[i, j]:.2f} \u00c5\n({pid:.0f}%)"
                col_t = WHITE if mat[i, j] > 0.42 else INK
            ax_c.text(j, i, txt, ha="center", va="center", fontsize=5.9, color=col_t, fontweight="bold" if i != j else "normal")
    ax_c.set_xticks(range(4))
    ax_c.set_yticks(range(4))
    ax_c.set_xticklabels(list(ISO_ORDER), fontsize=6.6, rotation=25)
    ax_c.set_yticklabels(list(ISO_ORDER), fontsize=6.6)
    for sp_nm in ("top", "right", "left", "bottom"):
        ax_c.spines[sp_nm].set_visible(True)
    cb = fig.colorbar(im_hm, cax=cax)
    cb.set_label("4-TM C\u03b1 RMSD (\u00c5)", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.3)

    fig_letter(fig, 0.014, 0.968, "a")
    fig_letter(fig, 0.014, 0.495, "b")
    fig_letter(fig, 0.502, 0.495, "c")
    save_clean(fig, "FigS1_af3_confidence_and_ppm2")


def build_figs2(fc_curve, propka_df):

    fig = plt.figure(figsize=(7.2, 6.9))

    panels = [
        ("luminal face", "Luminal face charge (e)", [0.085, 0.72, 0.39, 0.22], "a"),
        ("cytosolic face", "Cytosolic face charge (e)", [0.57, 0.72, 0.39, 0.22], "b"),
        ("cytosolic C-terminal tail", "C-terminal tail charge (e)", [0.085, 0.43, 0.39, 0.22], "c"),
        ("whole protein", "Whole-protein charge (e)", [0.57, 0.43, 0.39, 0.22], "d"),
    ]
    for part_nm, ylab, rect, let in panels:
        ax = fig.add_axes(rect)
        draw_ph_window(ax)
        ax.axhline(0.0, color=INK, lw=0.65, ls=(0, (3, 2)), zorder=1)
        for iso in ISO_ORDER:
            s_pk = fc_curve[(fc_curve.iso == iso) & (fc_curve.part == part_nm) & (fc_curve.pKa_source == "PROPKA")].sort_values("pH")
            s_md = fc_curve[(fc_curve.iso == iso) & (fc_curve.part == part_nm) & (fc_curve.pKa_source == "model")].sort_values("pH")
            ax.plot(s_pk["pH"], s_pk["charge"], color=ISO_COL[iso], lw=1.45, ls="-", label=f"{iso} PROPKA" if let == "a" else None, zorder=3)
            ax.plot(s_md["pH"], s_md["charge"], color=ISO_COL[iso], lw=1.0, ls=":", alpha=0.85, label=f"{iso} model" if let == "b" else None, zorder=2)
        ax.set_xlim(4.0, 8.0)
        ax.set_xlabel("pH", fontsize=7.2)
        ax.set_ylabel(ylab, fontsize=7.2)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        if let in ("a", "b"):
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=5.9, columnspacing=0.7)


    ax_e = fig.add_axes([0.085, 0.075, 0.875, 0.265])
    draw_ph_window(ax_e)
    ax_e.axhline(15.0, color=SLATE_LINE, lw=0.75, ls=(0, (4, 2.2)), zorder=1)
    ax_e.axhline(0.0, color=SLATE_FAINT, lw=0.7, ls=":", zorder=1)
    ax_e.axhline(-15.0, color=SLATE_LINE, lw=0.75, ls=(0, (4, 2.2)), zorder=1)
    for iso in ISO_ORDER:
        sub = propka_df[propka_df.iso == iso]
        non_his = sub[sub.res != "HIS"]
        his = sub[sub.res == "HIS"]
        ax_e.scatter(non_his["pKa"], non_his["z_A"], s=17, marker=ISO_MARK[iso],
                     facecolor=ISO_COL[iso], edgecolor=INK, lw=0.45, alpha=0.78, label=iso, zorder=3)
        if not his.empty:
            ax_e.scatter(his["pKa"], his["z_A"], s=44, marker=ISO_MARK[iso],
                         facecolor=CB_PURPLE, edgecolor=INK, lw=0.75, zorder=5)
    his_ann = [
        ("SYNGR1", 25, (-0.22, -3.5), "right"),
        ("SYNGR2", 52, (-0.22, 1.0), "right"),
        ("SYNGR4", 56, (-0.22, -3.5), "right"),
        ("SYNGR4", 130, (0.22, -2.0), "left"),
        ("SYNGR4", 2, (0.22, -2.5), "left"),
    ]
    halo_e = dict(facecolor=WHITE, edgecolor="none", alpha=0.80, pad=0.45)
    for iso_h, resi_h, (dx, dy), ha in his_ann:
        row_h = propka_df[(propka_df.iso == iso_h) & (propka_df.res == "HIS") & (propka_df.resi == resi_h)]
        if not row_h.empty:
            r0 = row_h.iloc[0]
            ax_e.text(float(r0.pKa) + dx, float(r0.z_A) + dy,
                      f"{iso_h} His{resi_h} (pKa {r0.pKa:.2f})",
                      fontsize=5.8, fontweight="bold", color=CB_PURPLE, ha=ha, va="center", bbox=halo_e, zorder=6)
    ax_e.text(6.375, -45.5, "pH 5.5-7.25 window", fontsize=5.9, color=CB_PURPLE, ha="center", va="bottom")
    ax_e.text(14.8, 17.5, "Luminal (+z)", fontsize=6.2, color=MUTED, ha="right", va="bottom")
    ax_e.text(14.8, -17.5, "Cytosolic (-z)", fontsize=6.2, color=MUTED, ha="right", va="top")
    ax_e.set_xlim(1.5, 15.2)
    ax_e.set_ylim(-48, 46)
    ax_e.set_xlabel("PROPKA 3.5.1 pKa")
    ax_e.set_ylabel("Bilayer normal z (\u00c5)")
    ax_e.grid(color=GRID, lw=0.5, zorder=0)
    ax_e.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=6.1)

    fig_letter(fig, 0.014, 0.976, "a")
    fig_letter(fig, 0.502, 0.976, "b")
    fig_letter(fig, 0.014, 0.678, "c")
    fig_letter(fig, 0.502, 0.678, "d")
    fig_letter(fig, 0.014, 0.365, "e")
    save_clean(fig, "FigS2_full_titration_and_propka")


def build_figs3(p2_ts, p2_sum, p2_build):

    fig = plt.figure(figsize=(7.2, 6.2))
    b_ls = {"A": "-", "B": "--", "C": ":"}
    b_al = {"A": 0.95, "B": 0.82, "C": 0.72}

    ts_specs = [
        ("cyto_anionic_contacts", "Cytosolic anionic contacts", [0.085, 0.555, 0.395, 0.345], (0, 6.5)),
        ("cyto_anionic_hbonds", "Cytosolic anionic H-bonds", [0.57, 0.555, 0.395, 0.345], (0, 9.2)),
        ("bundle_tilt_deg", "4-TM bundle tilt (deg)", [0.085, 0.095, 0.395, 0.345], (0, 14.5)),
    ]
    for idx_s, (col_nm, ylab, rect, ylims) in enumerate(ts_specs):
        ax = fig.add_axes(rect)
        draw_burnin_zone(ax, label_y=ylims[1] * 0.94 if idx_s == 0 else None)
        for iso in ("SYNGR1", "SYNGR3"):
            for bld in ("A", "B", "C"):
                sub = p2_ts[(p2_ts.iso == iso) & (p2_ts.build == bld)].sort_values("time_ns")
                yv = sub[col_nm].rolling(10, min_periods=1, center=True).mean()
                ax.plot(sub["time_ns"], yv, color=ISO_COL[iso], ls=b_ls[bld], lw=1.05, alpha=b_al[bld],
                        label=f"{iso}-{bld}", zorder=3)
        ax.set_xlim(0, 100)
        ax.set_ylim(*ylims)
        ax.set_xlabel("Simulation time (ns)")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        if idx_s == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(1.12, 1.04), ncol=6, fontsize=5.8, columnspacing=0.65, handlelength=1.5)


    ax_d = fig.add_axes([0.57, 0.095, 0.395, 0.345])
    species = ["CHL1", "POPC", "POPE", "SOPS", "PSM", "SAPI"]
    xd = np.arange(len(species))
    bw = 0.20
    combos = [
        ("SYNGR1", "cytosolic", CB_RED, None, "S1 cyto"),
        ("SYNGR3", "cytosolic", CB_BLUE, None, "S3 cyto"),
        ("SYNGR1", "luminal", WHITE, "///", "S1 lum"),
        ("SYNGR3", "luminal", CB_PALE, "...", "S3 lum"),
    ]
    for k, (iso, face, fc_c, ht, lbl) in enumerate(combos):
        off = (k - 1.5) * bw
        sub = p2_sum[(p2_sum.iso == iso) & (p2_sum.face == face)].set_index("lipid")
        means = [float(sub.loc[sp, "hbonds_mean"]) for sp in species]
        sds = [float(sub.loc[sp, "hbonds_sd"]) for sp in species]
        ec = ISO_COL[iso] if fc_c in (WHITE, CB_PALE) else INK
        ax_d.bar(xd + off, means, width=bw * 0.90, facecolor=fc_c, edgecolor=ec, lw=0.6, hatch=ht,
                 yerr=sds, capsize=1.5, error_kw=dict(lw=0.55, ecolor=INK), label=lbl, zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(species, fontsize=6.6)
    ax_d.set_ylabel("Protein-lipid H-bonds")
    ax_d.set_ylim(0, 9.2)
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_d.legend(loc="upper right", ncol=2, fontsize=5.9, columnspacing=0.6)

    fig_letter(fig, 0.014, 0.968, "a")
    fig_letter(fig, 0.502, 0.968, "b")
    fig_letter(fig, 0.014, 0.480, "c")
    fig_letter(fig, 0.502, 0.480, "d")
    save_clean(fig, "FigS3_md_per_build_timeseries")


def build_figs4(orth_sum, part_corr, cv_df, gn_sum):

    fig = plt.figure(figsize=(7.2, 6.2))


    ax_a = fig.add_axes([0.085, 0.565, 0.40, 0.355])
    clades = [
        ("clade:Mammals", "Mammals"),
        ("clade:Birds and reptiles", "Birds /\nreptiles"),
        ("clade:Amphibians and lobe-finned", "Amphibians /\nlobe-fin"),
        ("clade:Ray-finned fishes", "Ray-fin\nfishes"),
    ]
    xc = np.arange(len(clades))
    ax_a.axhline(0.0, color=INK, lw=0.65, ls=(0, (3, 2)), zorder=1)
    for iso in ISO_ORDER:
        sub = orth_sum[orth_sum.iso == iso].set_index("subset")
        y_cyto = [float(sub.loc[c[0], "cyto_q_pH7.25_mean"]) if c[0] in sub.index else np.nan for c in clades]
        y_lum5 = [float(sub.loc[c[0], "lum_q_pH5.5_mean"]) if c[0] in sub.index else np.nan for c in clades]
        ax_a.plot(xc, y_cyto, color=ISO_COL[iso], marker=ISO_MARK[iso], ls="-", lw=1.25, markersize=4.5, label=f"{iso} cyto", zorder=4)
        ax_a.plot(xc, y_lum5, color=ISO_COL[iso], marker=ISO_MARK[iso], ls=":", lw=1.0, markersize=4.0, mfc=WHITE, zorder=3)
    ax_a.set_xticks(xc)
    ax_a.set_xticklabels([c[1] for c in clades], fontsize=6.4)
    ax_a.set_ylabel("Mean clade charge (e)\nsolid=cyto 7.25, open=lum 5.5")
    ax_a.set_ylim(-3.6, 8.8)
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_a.legend(loc="upper right", ncol=2, fontsize=5.8, columnspacing=0.6)


    ax_b = fig.add_axes([0.56, 0.565, 0.31, 0.355])
    cax_b = fig.add_axes([0.885, 0.565, 0.022, 0.355])
    sub_pc = part_corr[part_corr.control.str.startswith("H (")]
    pairs_b = ["SYNGR1_vs_SYNGR3", "SYNGR1_vs_SYNGR2", "SYNGR2_vs_SYNGR3", "SYNGR1_vs_SYNGR4", "SYNGR2_vs_SYNGR4", "SYNGR3_vs_SYNGR4"]
    plbls_b = ["S1-S3", "S1-S2", "S2-S3", "S1-S4", "S2-S4", "S3-S4"]
    aas_b = ["K", "R", "D", "E"]
    mat_b = np.zeros((len(pairs_b), len(aas_b)), dtype=float)
    for pi, pr in enumerate(pairs_b):
        for ai, aa in enumerate(aas_b):
            hit = sub_pc[(sub_pc.pair == pr) & (sub_pc.charged_aa == aa)]
            mat_b[pi, ai] = float(hit["partial_rho"].mean()) if not hit.empty else 0.0
    im_b = ax_b.imshow(mat_b, cmap=CMAP_PRGN, norm=TwoSlopeNorm(vmin=-0.20, vcenter=0.0, vmax=0.70), aspect="auto")
    for pi in range(len(pairs_b)):
        for ai in range(len(aas_b)):
            v = mat_b[pi, ai]
            ax_b.text(ai, pi, f"{v:+.2f}", ha="center", va="center", fontsize=6.0,
                      color=WHITE if v > 0.46 or v < -0.15 else INK)
    ax_b.set_xticks(range(len(aas_b)))
    ax_b.set_xticklabels(aas_b, fontsize=7.0, fontweight="bold")
    ax_b.set_yticks(range(len(pairs_b)))
    ax_b.set_yticklabels(plbls_b, fontsize=6.6)
    ax_b.set_xlabel("Charged residue (partial | His)")
    for sp_nm in ("top", "right", "left", "bottom"):
        ax_b.spines[sp_nm].set_visible(True)
    cb_b = fig.colorbar(im_b, cax=cax_b)
    cb_b.set_label("Partial Spearman \u03c1", fontsize=6.8)
    cb_b.ax.tick_params(labelsize=6.3)


    ax_c = fig.add_axes([0.085, 0.095, 0.40, 0.355])
    cv_mis = cv_df[cv_df.consequence == "missense"].dropna(subset=["alphamissense_score", "phylop_conservation"]).copy()
    ax_c.axhline(0.564, color=CB_RED, lw=0.8, ls="--", zorder=1)
    ax_c.axhline(0.340, color=MUTED, lw=0.7, ls=":", zorder=1)
    for cls_q, col_q, lbl_q in [
        ("charge_preserving (0)", CB_GREY, "\u0394q = 0"),
        ("charge_gaining (+1)", CB_BLUE, "\u0394q = +1"),
        ("charge_losing (-1)", CB_RED, "\u0394q = -1"),
        ("other", CB_PURPLE, "|\u0394q|=2 / His"),
    ]:
        if cls_q == "other":
            sub_q = cv_mis[~cv_mis.charge_change_class.isin(["charge_preserving (0)", "charge_gaining (+1)", "charge_losing (-1)"])]
        else:
            sub_q = cv_mis[cv_mis.charge_change_class == cls_q]
        if not sub_q.empty:
            ax_c.scatter(sub_q["phylop_conservation"], sub_q["alphamissense_score"], s=22,
                         facecolor=col_q, edgecolor=INK, lw=0.45, alpha=0.86, label=lbl_q, zorder=3)
    ax_c.set_xlabel("Vertebrate PhyloP conservation")
    ax_c.set_ylabel("AlphaMissense pathogenicity")
    ax_c.set_ylim(-0.02, 1.03)
    ax_c.grid(color=GRID, lw=0.5, zorder=0)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=5.8, ncol=4, columnspacing=0.45, handletextpad=0.25)


    ax_d = fig.add_axes([0.56, 0.095, 0.40, 0.355])
    regs_d = ["luminal extramembrane", "membrane core", "cytosolic extramembrane", "cytosolic C-terminal tail"]
    xd = np.arange(len(regs_d))
    bw = 0.185
    for k, iso in enumerate(ISO_ORDER):
        off = (k - 1.5) * bw
        sub = gn_sum[(gn_sum.iso == iso) & (gn_sum.scheme == "subregion_4way")].set_index("region")
        dens = [float(sub.loc[rg, "missense_per_residue"]) for rg in regs_d]
        ax_d.bar(xd + off, dens, width=bw * 0.90, color=ISO_COL[iso], edgecolor=INK, lw=0.5, label=iso, zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(["Lum\nloop", "TM\ncore", "Cyto\nloop", "C-term\ntail"], fontsize=6.7)
    ax_d.set_ylabel("gnomAD v4 missense / residue")
    ax_d.set_ylim(0, 2.35)
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_d.legend(loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.6)

    fig_letter(fig, 0.014, 0.968, "a")
    fig_letter(fig, 0.502, 0.968, "b")
    fig_letter(fig, 0.014, 0.485, "c")
    fig_letter(fig, 0.502, 0.485, "d")
    save_clean(fig, "FigS4_clade_evolution_and_variant_spectra")


def build_fig4_chelation_rmsf(res_bld, res_sum, moi_df, spec):

    fig = plt.figure(figsize=(7.2, 6.8))


    ax_a = fig.add_axes([0.088, 0.705, 0.875, 0.245])
    cyto_s1 = res_sum[(res_sum.iso == "SYNGR1") & (res_sum.face == "cytosolic")].set_index("msa_col")
    cyto_s3 = res_sum[(res_sum.iso == "SYNGR3") & (res_sum.face == "cytosolic")].set_index("msa_col")
    common_cols = sorted(set(cyto_s1.index) | set(cyto_s3.index))
    active_cols = []
    for c in common_cols:
        v1 = float(cyto_s1.loc[c, "sops_hbonds_total_mean"]) if c in cyto_s1.index else 0.0
        v3 = float(cyto_s3.loc[c, "sops_hbonds_total_mean"]) if c in cyto_s3.index else 0.0
        if max(v1, v3) >= 0.03:
            active_cols.append(c)

    xa = np.arange(len(active_cols))
    bw = 0.36
    m1 = [float(cyto_s1.loc[c, "sops_hbonds_total_mean"]) if c in cyto_s1.index else 0.0 for c in active_cols]
    sd1 = [float(cyto_s1.loc[c, "sops_hbonds_total_sd"]) if c in cyto_s1.index else 0.0 for c in active_cols]
    m3 = [float(cyto_s3.loc[c, "sops_hbonds_total_mean"]) if c in cyto_s3.index else 0.0 for c in active_cols]
    sd3 = [float(cyto_s3.loc[c, "sops_hbonds_total_sd"]) if c in cyto_s3.index else 0.0 for c in active_cols]

    ax_a.bar(xa - bw * 0.52, m1, width=bw * 0.92, yerr=sd1, color=CB_RED, edgecolor=INK, lw=0.55,
             error_kw=dict(lw=0.75, ecolor=INK, capsize=2.0), label="SYNGR1", zorder=3)
    ax_a.bar(xa + bw * 0.52, m3, width=bw * 0.92, yerr=sd3, color=CB_BLUE, edgecolor=INK, lw=0.55,
             error_kw=dict(lw=0.75, ecolor=INK, capsize=2.0), label="SYNGR3", zorder=3)

    rng = np.random.default_rng(20261218)
    for idx_x, c in enumerate(active_cols):
        for iso_k, off_k, col_k in [("SYNGR1", -bw * 0.52, CB_RED), ("SYNGR3", bw * 0.52, CB_BLUE)]:
            sub_b = res_bld[(res_bld.iso == iso_k) & (res_bld.msa_col == c)]
            if not sub_b.empty:
                jit = rng.uniform(-0.055, 0.055, size=len(sub_b))
                ax_a.scatter(np.full(len(sub_b), idx_x + off_k) + jit, sub_b["sops_hbonds_total"],
                             s=13, facecolor=WHITE, edgecolor=col_k, lw=0.75, zorder=5)

    xtick_lbls = []
    for idx_x, c in enumerate(active_cols):
        l1 = cyto_s1.loc[c, "label"] if c in cyto_s1.index else "-"
        l3 = cyto_s3.loc[c, "label"] if c in cyto_s3.index else "-"
        seg = cyto_s3.loc[c, "segment"] if c in cyto_s3.index else cyto_s1.loc[c, "segment"]
        seg_disp = "CT" if seg == "CT_core" else seg
        star = "*" if (c in cyto_s3.index and bool(cyto_s3.loc[c, "is_pair_acquired_basic"])) else ""
        xtick_lbls.append(f"{l1}/{l3}{star}\n({seg_disp})")
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(xtick_lbls, fontsize=5.8)
    ax_a.set_ylabel("Cytosolic SOPS H-bonds / frame")
    ax_a.set_ylim(0, 2.28)
    ax_a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_a.text(0.012, 0.95, "* SYNGR3-acquired Arg (R91, R172)   |   IL1 Lys\u2192Arg triad: K99/R99, K102/R102, K103/R103",
              transform=ax_a.transAxes, fontsize=6.0, color=MUTED, ha="left", va="top")
    ax_a.legend(loc="upper right", ncol=2, fontsize=6.4)


    ax_b = fig.add_axes([0.088, 0.375, 0.41, 0.235])
    chems = [
        ("chem_Arg_sidechain_per_frame", "Arg\nguanidinium"),
        ("chem_Lys_sidechain_per_frame", "Lys\nammonium"),
        ("chem_polar_sidechain_per_frame", "Polar\nside chain"),
        ("chem_AspGlu_sidechain_per_frame", "Asp/Glu\ncarboxylate"),
        ("chem_backbone_per_frame", "Peptide\nbackbone"),
    ]
    xb = np.arange(len(chems))
    for iso_k, off_k in [("SYNGR1", -0.18), ("SYNGR3", 0.18)]:
        sub_m = moi_df[moi_df.iso == iso_k]
        means_c = [float(sub_m[c[0]].mean()) for c in chems]
        sds_c = [float(sub_m[c[0]].std(ddof=1)) for c in chems]
        ax_b.bar(xb + off_k, means_c, width=0.33, yerr=sds_c, color=ISO_COL[iso_k], edgecolor=INK, lw=0.55,
                 error_kw=dict(lw=0.75, ecolor=INK, capsize=2.0), label=iso_k, zorder=3)
        for xi, col_nm in enumerate(chems):
            vals = sub_m[col_nm[0]].to_numpy()
            ax_b.scatter(np.full(len(vals), xi + off_k), vals, s=13, facecolor=WHITE, edgecolor=ISO_COL[iso_k], lw=0.75, zorder=5)
    ax_b.text(0.18, 3.82, "p = 0.0034\n(84.4% Arg)", fontsize=6.0, fontweight="bold", color=CB_BLUE, ha="center", va="bottom")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([c[1] for c in chems], fontsize=6.0)
    ax_b.set_ylabel("Cytosolic SOPS H-bonds / frame")
    ax_b.set_ylim(0, 4.45)
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_b.legend(loc="upper right", fontsize=6.2)


    ax_c = fig.add_axes([0.575, 0.375, 0.388, 0.235])
    mois = [
        ("moiety_phosphate_per_frame", "Phosphate\nO11-O14"),
        ("moiety_serine_carboxylate_per_frame", "Serine\ncarboxylate"),
        ("moiety_glycerol_ester_per_frame", "Glycerol\nester"),
        ("moiety_serine_ammonium_per_frame", "Serine\nammonium"),
    ]
    xc = np.arange(len(mois))
    for iso_k, off_k in [("SYNGR1", -0.18), ("SYNGR3", 0.18)]:
        sub_m = moi_df[moi_df.iso == iso_k]
        means_m = [float(sub_m[c[0]].mean()) for c in mois]
        sds_m = [float(sub_m[c[0]].std(ddof=1)) for c in mois]
        ax_c.bar(xc + off_k, means_m, width=0.33, yerr=sds_m, color=ISO_COL[iso_k], edgecolor=INK, lw=0.55,
                 error_kw=dict(lw=0.75, ecolor=INK, capsize=2.0), label=iso_k, zorder=3)
        for xi, col_nm in enumerate(mois):
            vals = sub_m[col_nm[0]].to_numpy()
            ax_c.scatter(np.full(len(vals), xi + off_k), vals, s=13, facecolor=WHITE, edgecolor=ISO_COL[iso_k], lw=0.75, zorder=5)
    s1_act = moi_df[(moi_df.iso == "SYNGR1") & (moi_df.hbonded_sops_mol_frames > 0)]
    s3_act = moi_df[(moi_df.iso == "SYNGR3") & (moi_df.hbonded_sops_mol_frames > 0)]
    ax_c.text(0.98, 0.94,
              f"1-residue bidentate clamp:\nSYNGR3 {100*s3_act['same_res_bidentate_frac'].mean():.1f}% vs SYNGR1 {100*s1_act['same_res_bidentate_frac'].mean():.1f}%\n"
              f"\u22652 H-bonds/SOPS: {100*s3_act['multidentate_ge2_frac'].mean():.1f}% vs {100*s1_act['multidentate_ge2_frac'].mean():.1f}%",
              transform=ax_c.transAxes, fontsize=5.8, color=INK, ha="right", va="top",
              bbox=dict(facecolor=WHITE, edgecolor=GRID, lw=0.5, pad=2.0))
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[1] for c in mois], fontsize=6.1)
    ax_c.set_ylabel("SOPS moiety H-bonds / frame")
    ax_c.set_ylim(0, 3.25)
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)


    ax_d = fig.add_axes([0.088, 0.075, 0.875, 0.215])
    s1_core = res_sum[res_sum.iso == "SYNGR1"].sort_values("msa_col")
    s3_core = res_sum[res_sum.iso == "SYNGR3"].sort_values("msa_col")
    x_max_d = int(max(s1_core["msa_col"].max(), s3_core["msa_col"].max()))
    ax_d.set_xlim(1, x_max_d)
    ax_d.set_ylim(0, 4.35)
    ax_d.set_yticks([0, 1, 2, 3])
    tm_spans_d = []
    for r0, r1 in spec["isoforms"]["SYNGR1"]["tm_core_spans"]:
        sub_tm = s1_core[(s1_core.resnr >= r0) & (s1_core.resnr <= r1)]
        tm_spans_d.append((int(sub_tm["msa_col"].min()), int(sub_tm["msa_col"].max())))
    draw_tm_domain_track(ax_d, tm_spans_d, 3.88, 4.24, x_start=1, x_end=x_max_d)

    for sub_df, iso_k in [(s1_core, "SYNGR1"), (s3_core, "SYNGR3")]:
        cols_x = sub_df["msa_col"].to_numpy()
        mu_y = sub_df["ca_rmsf_A_mean"].to_numpy()
        sd_y = sub_df["ca_rmsf_A_sd"].to_numpy()
        ax_d.fill_between(cols_x, np.maximum(0.0, mu_y - sd_y), mu_y + sd_y, color=ISO_COL[iso_k], alpha=0.17, lw=0, zorder=2)
        ax_d.plot(cols_x, mu_y, color=ISO_COL[iso_k], lw=1.2, label=iso_k, zorder=4)

    for dc in (59, 68):
        ax_d.plot([dc, dc], [0.0, 3.84], color=CB_OCHRE, lw=0.85, ls=":", zorder=2)
    ax_d.text(63.5, 1.38, "EL1\nCys59-Cys68", fontsize=5.7, color=CB_OCHRE, fontweight="bold", ha="center", va="bottom",
              bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.88, pad=0.4))
    ax_d.text(97.5, 1.55, "IL1 Arg/Lys\nchelation belt", fontsize=5.8, color=CB_BLUE, fontweight="bold", ha="center")
    ax_d.set_xlabel("Aligned structured-core column (residues 1-177 / 1-175)")
    ax_d.set_ylabel("Post-burn C\u03b1 RMSF (\u00c5)")
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_d.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=6.3)

    fig_letter(fig, 0.014, 0.972, "a")
    fig_letter(fig, 0.014, 0.635, "b")
    fig_letter(fig, 0.512, 0.635, "c")
    fig_letter(fig, 0.014, 0.312, "d")
    save_clean(fig, "Fig4_residue_ps_chelation_and_dynamics")


def build_figs5_potential_sensitivity(pot_z, z_sweep, trim_pk, perm_df, cv_df, sasa_df):

    fig = plt.figure(figsize=(7.2, 6.1))


    ax_a = fig.add_axes([0.088, 0.565, 0.40, 0.345])
    ax_a.set_xlim(-32, 33)
    ax_a.set_ylim(-22, 41)
    draw_span_bracket(ax_a, -15.0, 15.0, y_bar=-18.8, tick_h=2.2, label="Hydrocarbon core (\u00b115 \u00c5)")
    ax_a.axhline(0.0, color=INK, lw=0.65, ls=(0, (3, 2)), zorder=1)
    for iso in ISO_ORDER:
        sub725 = pot_z[(pot_z.iso == iso) & (pot_z.pH == 7.25)].sort_values("z_mid_A")
        ax_a.plot(sub725["z_mid_A"], sub725["phi_mean_mV"], color=ISO_COL[iso], lw=1.25, ls="-", label=f"{iso} (7.25)", zorder=4)
        if iso in ("SYNGR2", "SYNGR4"):
            sub55 = pot_z[(pot_z.iso == iso) & (pot_z.pH == 5.5) & (pot_z.z_mid_A > 10.0)].sort_values("z_mid_A")
            ax_a.plot(sub55["z_mid_A"], sub55["phi_mean_mV"], color=ISO_COL[iso], lw=1.15, ls=":", label=f"{iso} (5.5 lum)", zorder=4)
    ax_a.set_xlabel("Membrane normal z (\u00c5, cytosolic \u2192 luminal)")
    ax_a.set_ylabel("Screened surface potential \u03a6 (mV)")
    ax_a.grid(color=GRID, lw=0.5, zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=5.4, ncol=3, columnspacing=0.45, handletextpad=0.25)


    ax_b = fig.add_axes([0.57, 0.565, 0.395, 0.345])
    ax_b.set_xlim(-5.0, 5.0)
    ax_b.set_ylim(-3.8, 9.5)
    draw_span_bracket(ax_b, -3.0, 3.0, y_bar=-3.3, tick_h=0.45, label="\u00b13 \u00c5 midplane window")
    ax_b.axhline(0.0, color=INK, lw=0.65, ls=(0, (3, 2)), zorder=1)
    for iso in ISO_ORDER:
        sub_z = z_sweep[z_sweep.iso == iso].sort_values("z_cut_A")
        ax_b.plot(sub_z["z_cut_A"], sub_z["q_lum_pH5.5"], color=ISO_COL[iso], lw=1.25, ls="-", label=f"{iso} lum (5.5)", zorder=4)
        ax_b.plot(sub_z["z_cut_A"], sub_z["q_cyto_pH7.25"], color=ISO_COL[iso], lw=1.1, ls="--", zorder=3)
    mean_dpka = float(trim_pk["delta_pKa_trim_minus_full"].abs().mean())
    ax_b.text(0.03, 0.96,
              f"Midplane \u00b13 \u00c5: max |\u0394q| = 0.03 e\nCore vs full PROPKA (n={len(trim_pk)}): mean |\u0394pKa| = {mean_dpka:.3f}",
              transform=ax_b.transAxes, fontsize=5.5, color=INK, ha="left", va="top",
              bbox=dict(facecolor=WHITE, edgecolor=GRID, lw=0.5, pad=2.0))
    ax_b.set_xlabel("Midplane cutoff shift \u0394z (\u00c5)")
    ax_b.set_ylabel("Luminal (solid) / cytosolic (dashed) q (e)")
    ax_b.grid(color=GRID, lw=0.5, zorder=0)


    ax_c = fig.add_axes([0.088, 0.095, 0.40, 0.36])
    mam = perm_df[(perm_df.subset == "mammals_qc80") & (
        ((perm_df.compartment == "luminal face") & (perm_df.pH == 5.5)) |
        (perm_df.compartment.isin(["cytosolic face", "cytosolic C-terminal tail"]))
    )].copy()
    comps_c = [("luminal face", "Luminal\nface (5.5)"), ("cytosolic face", "Cytosolic\nface (7.25)"), ("cytosolic C-terminal tail", "C-terminal\ntail (7.25)")]
    xc = np.arange(len(comps_c))
    bw = 0.185
    ax_c.axhline(1.0, color=INK, lw=0.8, ls="--", zorder=2)
    for k, iso in enumerate(ISO_ORDER):
        off = (k - 1.5) * bw
        sub_i = mam[mam.iso == iso].set_index("compartment")
        vals = [float(sub_i.loc[c[0], "var_obs_over_null"]) for c in comps_c]
        pvals = [float(sub_i.loc[c[0], "perm_two_sided_p"]) for c in comps_c]
        ax_c.bar(xc + off, vals, width=bw * 0.90, color=ISO_COL[iso], edgecolor=INK, lw=0.5, label=iso, zorder=3)
        for xi, (vv, pv) in enumerate(zip(vals, pvals)):
            if pv < 0.05:
                y_star = max(vv + 0.14, 1.10) if (0.78 < vv < 1.0) else vv + 0.14
                ax_c.text(xi + off, y_star, "*", fontsize=7.5, fontweight="bold", color=ISO_COL[iso], ha="center", va="bottom",
                          bbox=dict(facecolor=WHITE, edgecolor="none", alpha=0.75, pad=0.1))
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[1] for c in comps_c], fontsize=6.5)
    ax_c.set_ylabel("Mammalian charge variance (obs / null)")
    ax_c.set_ylim(0, 8.1)
    ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax_c.legend(loc="upper left", ncol=2, fontsize=5.9, columnspacing=0.5)


    ax_d = fig.add_axes([0.57, 0.095, 0.395, 0.36])
    sasa_map = {(r.iso, int(r.resi)): (float(r.rsasa), r.exposure_class) for r in sasa_df.itertuples()}
    cv_m = cv_df[cv_df.consequence == "missense"].dropna(subset=["alphamissense_score"]).copy()
    cv_m["exp_cls"] = [sasa_map.get((r.iso, int(r.resi)), (np.nan, "CT_tail_disordered"))[1] for r in cv_m.itertuples()]
    cats_d = [
        ("TM_buried", "TM buried\n(rSASA<0.2)", CB_RED),
        ("TM_lipid_exposed", "TM lipid\n(rSASA\u22650.2)", CB_GREEN),
        ("Extramembranous_core", "Core\nloops", CB_BLUE),
        ("CT_tail_disordered", "Disordered\ntail", CB_PALE),
    ]
    xd = np.arange(len(cats_d))
    ax_d.axhline(0.564, color=CB_RED, lw=0.75, ls="--", zorder=1)
    rng_d = np.random.default_rng(20261218)
    for xi, (ck, clbl, ccol) in enumerate(cats_d):
        vals = cv_m[cv_m.exp_cls == ck]["alphamissense_score"].to_numpy(dtype=float)
        bp = ax_d.boxplot([vals], positions=[xi], widths=0.46, patch_artist=True, showfliers=False,
                          medianprops=dict(color=INK if ck == "CT_tail_disordered" else WHITE, lw=1.2),
                          boxprops=dict(facecolor=ccol, edgecolor=INK, lw=0.55, alpha=0.88),
                          whiskerprops=dict(color=INK, lw=0.55), capprops=dict(color=INK, lw=0.55), zorder=3)
        jit = rng_d.uniform(-0.13, 0.13, size=len(vals))
        ax_d.scatter(np.full(len(vals), xi) + jit, vals, s=14, facecolor=WHITE, edgecolor=INK, lw=0.55, alpha=0.9, zorder=4)
    ax_d.text(0.5, 0.96, "TM buried vs lipid: p = 0.0061 (rSASA \u03c1 = -0.53)",
              transform=ax_d.transAxes, fontsize=5.8, fontweight="bold", color=INK, ha="center", va="top")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([c[1] for c in cats_d], fontsize=6.1)
    ax_d.set_ylabel("ClinVar AlphaMissense score")
    ax_d.set_ylim(-0.02, 1.09)
    ax_d.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    fig_letter(fig, 0.014, 0.968, "a")
    fig_letter(fig, 0.505, 0.968, "b")
    fig_letter(fig, 0.014, 0.485, "c")
    fig_letter(fig, 0.505, 0.485, "d")
    save_clean(fig, "FigS5_electrostatic_potential_and_sensitivity")


def main():
    if not os.path.isfile(os.path.join(REND, "pymol_calibration.json")):
        subprocess.run([PYMOL_PY, os.path.join(ROOT, "codes", "render_pymol_panels.py")], check=True)

    spec = json.load(open(os.path.join(INP, "build_spec.json")))
    cal = json.load(open(os.path.join(REND, "pymol_calibration.json")))
    rmsd_info = json.load(open(os.path.join(RES, "tm_superposition_rmsd.json")))
    fc_sum = pd.read_csv(os.path.join(RES, "face_charge_summary.csv"))
    fc_curve = pd.read_csv(os.path.join(RES, "face_charge_by_pH.csv"))
    plddt_df = pd.read_csv(os.path.join(INP, "syngr_af3_plddt.csv"))
    ppm_df = pd.read_csv(os.path.join(INP, "syngr_ppm2_parameters.csv"))
    propka_df = pd.read_csv(os.path.join(INP, "syngr_propka_2024_models.csv"))
    p2_sum = pd.read_csv(os.path.join(RES, "part2_summary_contacts_hbonds.csv"))
    p2_build = pd.read_csv(os.path.join(RES, "part2_per_build_contacts_hbonds.csv"))
    p2_geom_sum = pd.read_csv(os.path.join(RES, "part2_summary_geometry.csv"))
    p2_geom_build = pd.read_csv(os.path.join(RES, "part2_per_build_geometry.csv"))
    p2_ts = pd.read_csv(os.path.join(RES, "part2_timeseries_anionic_and_geometry.csv"))
    orth_per_sp = pd.read_csv(os.path.join(RES, "ortholog_per_species_side_charge.csv"))
    orth_sum = pd.read_csv(os.path.join(RES, "ortholog_side_charge_summary.csv"))
    prof_df = pd.read_csv(os.path.join(RES, "ortholog_position_profiles.csv"))
    aa_corr = pd.read_csv(os.path.join(RES, "ortholog_aa_correlations.csv"))
    part_corr = pd.read_csv(os.path.join(RES, "ortholog_partial_correlations.csv"))
    cv_sum = pd.read_csv(os.path.join(RES, "clinvar_side_charge_summary.csv"))
    cv_df = pd.read_csv(os.path.join(RES, "clinvar_variants_by_side_and_charge.csv"))
    gn_sum = pd.read_csv(os.path.join(RES, "gnomad_side_charge_summary.csv"))
    var_rec = json.load(open(os.path.join(RES, "variants_analysis_receipt.json")))
    res_bld = pd.read_csv(os.path.join(RES, "md_residue_chelation_per_build.csv"))
    res_sum = pd.read_csv(os.path.join(RES, "md_residue_chelation_summary.csv"))
    moi_df = pd.read_csv(os.path.join(RES, "md_sops_geometry_and_moieties.csv"))
    pot_z = pd.read_csv(os.path.join(RES, "electrostatic_potential_z_profile.csv"))
    z_sweep = pd.read_csv(os.path.join(RES, "electrostatic_z_sweep.csv"))
    trim_pk = pd.read_csv(os.path.join(RES, "propka_trimmed_vs_full_core.csv"))
    perm_df = pd.read_csv(os.path.join(RES, "ortholog_charge_variance_null.csv"))
    sasa_df = pd.read_csv(os.path.join(RES, "core_residue_sasa_rsasa.csv"))

    for fn in os.listdir(REND):
        if fn.endswith(".png"):
            strip_png_chunks(os.path.join(REND, fn))

    build_fig1(spec, fc_sum, fc_curve, cal, rmsd_info)
    build_fig2(p2_sum, p2_build)
    build_fig3_md_shell(p2_sum, p2_build, p2_geom_build, p2_geom_sum, p2_ts)
    build_fig4_chelation_rmsf(res_bld, res_sum, moi_df, spec)
    build_fig4_orthologs(orth_per_sp, orth_sum, prof_df, aa_corr, spec)
    build_fig5_variants(cv_sum, gn_sum, var_rec, cal)
    build_figs1(plddt_df, ppm_df, rmsd_info, spec)
    build_figs2(fc_curve, propka_df)
    build_figs3(p2_ts, p2_sum, p2_build)
    build_figs4(orth_sum, part_corr, cv_df, gn_sum)
    build_figs5_potential_sensitivity(pot_z, z_sweep, trim_pk, perm_df, cv_df, sasa_df)
    print("Built all 6 main figures and 5 supplementary figures (PNG + SVG).")


if __name__ == "__main__":
    main()
