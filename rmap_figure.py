"""Raman Map Maker - the figure for the paper (matplotlib only; no Streamlit here).

One function, ``draw``, makes the map (or the strip of line averages), the depth profile, or
both, from the numbers the app has already computed. Every text in the figure is an option, in
the same markup as Raman Maker / XRD Maker (``rich_text.rich``): ``cm^{-1}``, ``Yb_{2}Si_{2}O_{7}``,
``<i>…</i>``, ``<b>…</b>``.

All positions are worked out in millimetres from the figure size, so the axes of the strip and
of the profile below it line up exactly and the canvas is never cropped on export.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm, to_hex
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator

from figure_style import FONT_FAMILIES, STYLE_DEFAULTS, font_rcparams
from rich_text import rich

FIGURE_FORMAT = "raman-map-maker-figure"
FAIL_GREY = "#C8C8C8"
MM_PER_PT = 25.4 / 72.0

QUANTITY_LABELS = {
    "shift": "Shift (cm^{-1})",
    "centre": "Band position (cm^{-1})",
    "fwhm": "FWHM (cm^{-1})",
    "height": "Height (counts)",
    "snr": "S/N",
    "se": "Standard error (cm^{-1})",
}
DIVERGING = ("RdBu_r", "coolwarm", "PuOr_r", "BrBG_r")
SEQUENTIAL = ("viridis", "cividis", "magma", "Greys")
COLORMAPS = DIVERGING + SEQUENTIAL


def default_cmap(quantity: str) -> str:
    return "RdBu_r" if quantity == "shift" else "viridis"


FIG_DEFAULTS = {
    "content": "both",            # map | profile | both
    "layout": "stack",            # stack: map above the profile, one depth axis | side: next to each other
    "quantity": "shift",
    "width_mm": 88.0,
    "height_mm": 75.0,
    "font_pt": 7.0,
    "font_family": "Arial",
    # texts (empty = not drawn)
    "label_depth": "Depth from surface (µm)",
    "label_position": "Position along surface (µm)",
    "label_profile": "Shift from reference (cm^{-1})",
    "label_colorbar": QUANTITY_LABELS["shift"],
    "panel_map": "",
    "panel_profile": "",
    # ranges and ticks (step 0 = automatic)
    "x_auto": True, "x_min": 0.0, "x_max": 40.0, "x_step": 0.0,
    "y_auto": True, "y_min": -1.0, "y_max": 4.0, "y_step": 0.0,
    "c_auto": True, "c_min": -4.0, "c_max": 4.0,
    "cmap": "RdBu_r",
    "colorbar": "auto",           # auto (above when stacked, right otherwise) | right | top
    "strip_mm": 5.0,              # height of the strip of line averages when stacked
    "map_share": 0.5,             # side layout: part of the width taken by the map panel
    # appearance
    "color": "#0072B2",
    "marker_size": 3.5,
    "line_width": 0.9,
    "axes_width": 0.5,
    "tick_length": 2.5,
    "error_bars": True,
    "connect": True,
    "points": True,
    "ref_band": True,
    "zero_line": True,
    "surface_line": True,
    "box": False,
    # margins around the axes (mm)
    "margin_auto": True, "margin_left": 13.0, "margin_right": 2.5, "margin_bottom": 9.5, "margin_top": 2.5,
}
FIG_CHOICES = {
    "content": ("both", "map", "profile"),
    "layout": ("stack", "side"),
    "quantity": tuple(QUANTITY_LABELS),
    "font_family": tuple(FONT_FAMILIES),
    "cmap": COLORMAPS,
    "colorbar": ("auto", "right", "top"),
}
FIG_BOUNDS = {
    "width_mm": (40.0, 250.0), "height_mm": (20.0, 250.0), "font_pt": (5.0, 14.0),
    "x_min": (-1e4, 1e4), "x_max": (-1e4, 1e4), "x_step": (0.0, 1e4),
    "y_min": (-1e4, 1e4), "y_max": (-1e4, 1e4), "y_step": (0.0, 1e4),
    "c_min": (-1e6, 1e6), "c_max": (-1e6, 1e6),
    "strip_mm": (2.0, 40.0), "map_share": (0.2, 0.8),
    "marker_size": (0.5, 12.0), "line_width": (0.2, 4.0), "axes_width": (0.2, 3.0), "tick_length": (0.5, 10.0),
    "margin_left": (0.0, 60.0), "margin_right": (0.0, 60.0), "margin_bottom": (0.0, 60.0), "margin_top": (0.0, 60.0),
}
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


def figure_options(options: dict | None = None) -> dict:
    """Defaults + the given options, with unknown keys dropped and every value checked.

    A value of the wrong type or outside its range falls back to the default, so a settings file
    written by hand (or by another version) cannot break the figure.
    """
    out = dict(FIG_DEFAULTS)
    for key, value in (options or {}).items():
        if key not in FIG_DEFAULTS:
            continue
        default = FIG_DEFAULTS[key]
        if key in FIG_CHOICES:
            if value in FIG_CHOICES[key]:
                out[key] = value
        elif isinstance(default, bool):
            if isinstance(value, (bool, np.bool_)):
                out[key] = bool(value)
        elif isinstance(default, float):
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value):
                lo, hi = FIG_BOUNDS[key]
                out[key] = float(min(max(float(value), lo), hi))
        elif key == "color":
            if isinstance(value, str) and _HEX.fullmatch(value.strip()):
                out[key] = value.strip().upper()
        elif isinstance(value, str):
            out[key] = value[:200]
    return out


@dataclass
class FigureData:
    """What the figure is drawn from. One entry per fitted spectrum unless stated."""
    depth: np.ndarray           # depth from the surface (µm)
    other: np.ndarray           # position along the surface, from the map's first line (µm)
    ok: np.ndarray              # passed the checks
    values: dict                # quantity -> array (all fitted spectra; failed ones are hidden in the map)
    prof: pd.DataFrame          # depth profile (rmap_core.profile)
    step_depth: float           # step along the depth axis (µm)
    ref_from: float             # the reference region starts at this depth (µm)
    has_reference: bool
    line_mode: bool             # every fitted spectrum is the average of one line of equal depth


def figure_data(binned, judged: pd.DataFrame, prof: pd.DataFrame, info: dict, axis: str, depth, ref_from: float, line_mode: bool) -> FigureData:
    """FigureData from what rmap_core returns (judged must already carry the 'shift' column)."""
    other = np.asarray(binned.ypos if axis == "x" else binned.xpos, float)
    return FigureData(depth=np.asarray(depth, float), other=other - other.min(), ok=judged["ok"].to_numpy(bool),
                      values={q: judged[q].to_numpy(float) for q in QUANTITY_LABELS}, prof=prof,
                      step_depth=float(binned.step_x if axis == "x" else binned.step_y), ref_from=float(ref_from),
                      has_reference=bool(info.get("ref_n", 0)), line_mode=bool(line_mode))


def grid(depth, other, values):
    """2-D array [other, depth] with depth increasing to the right, the axis values, and the index of each cell."""
    d, o = np.round(np.asarray(depth, float), 6), np.round(np.asarray(other, float), 6)
    d_vals, o_vals = np.unique(d), np.unique(o)
    di, oi = np.searchsorted(d_vals, d), np.searchsorted(o_vals, o)
    z = np.full((len(o_vals), len(d_vals)), np.nan)
    z[oi, di] = np.asarray(values, float)
    idx = np.full((len(o_vals), len(d_vals)), -1)
    idx[oi, di] = np.arange(len(d))
    return z, d_vals, o_vals, idx


def auto_color_limits(quantity: str, values) -> tuple[float, float]:
    """Colour range used when it is left automatic (the shift is symmetric about zero)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (-1.0, 1.0) if quantity == "shift" else (0.0, 1.0)
    if quantity == "shift":
        lim = float(max(np.percentile(np.abs(v), 98), 0.5))
        return -lim, lim
    lo, hi = float(v.min()), float(v.max())
    return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)


def _text_mm(font_pt: float, lines: float = 1.0) -> float:
    return lines * font_pt * MM_PER_PT


def has_unsupported_glyphs(text: str) -> bool:
    """True for characters the bundled fonts (Liberation Sans/Serif) cannot draw, e.g. kana and kanji."""
    return any(ord(ch) >= 0x2E80 for ch in str(text or ""))


def draw(data: FigureData, options: dict | None = None):
    """Draw the figure. Returns (figure, style for figure_style.export_figure, notes).

    notes: list of (Japanese, English) remarks on things the figure could not do as asked.
    """
    o = figure_options(options)
    notes: list[tuple[str, str]] = []
    W, H, fs = o["width_mm"], o["height_mm"], o["font_pt"]
    tick_fs = fs - 0.5
    style = {**STYLE_DEFAULTS, "font_family": o["font_family"], "axes_line_width": o["axes_width"], "tick_length": o["tick_length"],
             "margin_left": 0.0, "margin_right": 1.0, "margin_bottom": 0.0, "margin_top": 1.0}
    rc = {**font_rcparams(style), "font.size": fs, "axes.labelsize": fs, "xtick.labelsize": tick_fs, "ytick.labelsize": tick_fs,
          "xtick.direction": "out", "ytick.direction": "out", "axes.labelpad": 2.0, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0}

    quantity = o["quantity"]
    vals = np.asarray(data.values[quantity], float).copy()
    vals[~np.asarray(data.ok, bool)] = np.nan
    z, d_vals, o_vals, _ = grid(data.depth, data.other, vals)
    strip = len(o_vals) == 1
    sd = float(d_vals[1] - d_vals[0]) if len(d_vals) > 1 else float(data.step_depth or 1.0)
    so = float(o_vals[1] - o_vals[0]) if len(o_vals) > 1 else 1.0
    extent = [d_vals[0] - sd / 2, d_vals[-1] + sd / 2, o_vals[0] - so / 2, o_vals[-1] + so / 2]
    p = data.prof[data.prof["n_ok"] > 0]

    content = o["content"]
    with_map, with_prof = content in ("map", "both"), content in ("profile", "both")
    stacked = content == "both" and o["layout"] == "stack"

    # ---- depth range
    if not o["x_auto"] and o["x_max"] > o["x_min"]:
        xlim_map = xlim_prof = (o["x_min"], o["x_max"])
    else:
        if not o["x_auto"]:
            notes.append(("深さの範囲は 最小 < 最大 にしてください（自動の範囲で描いています）。", "Depth range needs min < max (drawn with the automatic range)."))
        xlim_map = (extent[0], extent[1])
        first = float(p["depth_um"].min()) - data.step_depth if len(p) else 0.0
        xlim_prof = xlim_map if stacked else (min(0.0, first), extent[1])

    # ---- margins (mm)
    cb_where = o["colorbar"] if o["colorbar"] != "auto" else ("top" if stacked else "right")
    if o["margin_auto"]:
        ml, mr, mb, mt = 3.5 + 1.35 * fs, 2.5, 3.0 + 0.95 * fs, 2.5
    else:
        ml, mr, mb, mt = o["margin_left"], o["margin_right"], o["margin_bottom"], o["margin_top"]
    cb_right = 5.0 + 1.25 * fs          # bar, ticks, tick labels and label to the right of a map
    cb_top = 5.2 + _text_mm(tick_fs)    # gap, bar, ticks and tick labels above a map

    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(W / 25.4, H / 25.4))

        def place(x0, y0, w, h):
            return fig.add_axes([x0 / W, y0 / H, max(w, 1.0) / W, max(h, 1.0) / H])

        def style_axes(ax):
            ax.tick_params(which="both", length=o["tick_length"], width=o["axes_width"], direction="out")
            for spine in ax.spines.values():
                spine.set_linewidth(o["axes_width"])

        def depth_ticks(ax):
            if o["x_step"] > 0:
                lo_, hi_ = ax.get_xlim()
                if abs(hi_ - lo_) / o["x_step"] <= 60:
                    ax.xaxis.set_major_locator(MultipleLocator(o["x_step"]))
                else:
                    notes.append(("深さの目盛り間隔が細かすぎます（自動にしています）。", "The depth tick step is too fine (automatic ticks used)."))

        def panel_letter(text, x0, y_top):
            if text:
                fig.text((x0 + 0.6) / W, (y_top + 0.3) / H, rich(text), ha="left", va="top", fontsize=fs + 1, fontweight="bold")

        def draw_map(x0, y0, w, h, cb, x_labels: bool, bar_mm: float | None = None):
            """Map in the box (x0, y0, w, h); the colour bar goes outside it ('right': to the right, 'top': above).

            bar_mm: length of a bar on the right when it should be longer than the map is tall (a thin strip);
            it then hangs down from the top of the map.
            """
            ax = place(x0, y0, w, h)
            ax.imshow(np.zeros_like(z), cmap=ListedColormap([FAIL_GREY]), extent=extent, origin="lower", aspect="auto", interpolation="nearest")
            if o["c_auto"] or not o["c_max"] > o["c_min"]:
                if not o["c_auto"]:
                    notes.append(("色の範囲は 最小 < 最大 にしてください（自動の範囲で描いています）。", "Colour range needs min < max (drawn with the automatic range)."))
                c_lo, c_hi = auto_color_limits(quantity, vals)
            else:
                c_lo, c_hi = o["c_min"], o["c_max"]
            norm = TwoSlopeNorm(0.0, c_lo, c_hi) if (quantity == "shift" and c_lo < 0 < c_hi) else Normalize(c_lo, c_hi)
            im = ax.imshow(z, cmap=o["cmap"], norm=norm, extent=extent, origin="lower", aspect="auto", interpolation="nearest")
            ax.set_xlim(*xlim_map)
            ax.set_ylim(extent[2], extent[3])
            if o["surface_line"] and xlim_map[0] < 0 < xlim_map[1]:
                ax.axvline(0, color="black", lw=o["axes_width"] + 0.3, ls=(0, (4, 2)))
            style_axes(ax)
            depth_ticks(ax)
            if x_labels:
                ax.set_xlabel(rich(o["label_depth"]))
            else:
                ax.tick_params(labelbottom=False)
            if strip:
                ax.set_yticks([])
            else:
                ax.set_ylabel(rich(o["label_position"]))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if cb == "right":
                bh = max(h, bar_mm or 0.0)
                cax = place(x0 + w + 1.5, y0 + h - bh, 2.2, bh)
                bar = fig.colorbar(im, cax=cax, orientation="vertical")
                if bh < 14:
                    bar.locator = MaxNLocator(nbins=2)
                    bar.update_ticks()
                bar.set_label(rich(o["label_colorbar"]))
            else:
                bw = min(max(0.45 * w, 22.0), w)
                cax = place(x0 + w - bw, y0 + h + 1.5, bw, 2.0)
                bar = fig.colorbar(im, cax=cax, orientation="horizontal")
                cax.xaxis.set_ticks_position("top")
                bar.locator = MaxNLocator(nbins=4)
                bar.update_ticks()
                if o["label_colorbar"]:
                    cax.text(-0.04, 0.5, rich(o["label_colorbar"]), transform=cax.transAxes, ha="right", va="center", fontsize=fs)
            bar.outline.set_linewidth(o["axes_width"])
            cax.tick_params(length=min(o["tick_length"], 2.0), width=o["axes_width"], labelsize=tick_fs, pad=1.5)
            return ax

        def fit_box(x0, y0, w, h):
            """Largest box with square pixels inside (x0, y0, w, h), kept at the top left."""
            if strip:
                return x0, y0, w, h
            ratio = (extent[3] - extent[2]) / max(xlim_map[1] - xlim_map[0], 1e-9)     # height / width in data units
            if w * ratio <= h:
                return x0, y0 + h - w * ratio, w, w * ratio
            return x0, y0, h / ratio, h

        def draw_profile(x0, y0, w, h):
            ax = place(x0, y0, w, h)
            if o["ref_band"] and data.has_reference:
                ax.axvspan(data.ref_from, max(xlim_prof[1], data.ref_from), color="0.9", lw=0, zorder=0)
            if o["zero_line"]:
                ax.axhline(0, color="0.45", lw=o["axes_width"], ls=(0, (4, 2)), zorder=1)
            if o["points"] and not data.line_mode:
                ok = np.asarray(data.ok, bool)
                ax.plot(np.asarray(data.depth)[ok], np.asarray(data.values["shift"], float)[ok], "o", ms=max(o["marker_size"] * 0.6, 0.8),
                        mfc="0.7", mec="none", zorder=2)
            fmt = "o-" if o["connect"] else "o"
            if o["error_bars"]:
                ax.errorbar(p["depth_um"], p["shift"], yerr=p["shift_ci95"].fillna(0), fmt=fmt, ms=o["marker_size"], lw=o["line_width"],
                            color=o["color"], mfc=o["color"], mec="white", mew=0.4, ecolor=o["color"], elinewidth=max(o["line_width"] * 0.8, 0.3),
                            capsize=o["marker_size"] * 0.5, capthick=max(o["line_width"] * 0.8, 0.3), zorder=3)
            else:
                ax.plot(p["depth_um"], p["shift"], fmt, ms=o["marker_size"], lw=o["line_width"], color=o["color"], mfc=o["color"],
                        mec="white", mew=0.4, zorder=3)
            ax.set_xlim(*xlim_prof)
            if not o["y_auto"]:
                if o["y_max"] > o["y_min"]:
                    ax.set_ylim(o["y_min"], o["y_max"])
                else:
                    notes.append(("シフトの範囲は 最小 < 最大 にしてください（自動の範囲で描いています）。", "Shift range needs min < max (drawn with the automatic range)."))
            if o["y_step"] > 0:
                lo_, hi_ = ax.get_ylim()
                if abs(hi_ - lo_) / o["y_step"] <= 60:
                    ax.yaxis.set_major_locator(MultipleLocator(o["y_step"]))
                else:
                    notes.append(("シフトの目盛り間隔が細かすぎます（自動にしています）。", "The shift tick step is too fine (automatic ticks used)."))
            ax.set_xlabel(rich(o["label_depth"]))
            ax.set_ylabel(rich(o["label_profile"]))
            style_axes(ax)
            depth_ticks(ax)
            if not o["box"]:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
            return ax

        axes = {}
        if stacked:
            extra_r = cb_right if cb_where == "right" else 0.0
            extra_t = cb_top if cb_where == "top" else 0.0
            w = W - ml - mr - extra_r
            gap = 2.5
            room = H - mb - mt - extra_t - gap
            if strip:
                hm = min(o["strip_mm"], max(room - 12.0, 2.0))
            else:
                hm = w * (extent[3] - extent[2]) / max(xlim_map[1] - xlim_map[0], 1e-9)
                if hm > room - 25.0:
                    hm = max(room - 25.0, 5.0)
                    notes.append(("図の高さが足りず、マップの縦横比が 1:1 になっていません。高さを増やすか、横並びにしてください。",
                                  "The figure is not tall enough for square pixels in the map. Make it taller or use the side-by-side layout."))
            hp = room - hm
            if hp < 10.0:
                notes.append(("図の高さが足りません。", "The figure is not tall enough."))
            axes["profile"] = draw_profile(ml, mb, w, hp)
            axes["map"] = draw_map(ml, mb + hp + gap, w, hm, cb_where, x_labels=False, bar_mm=min(25.0, hm + gap + hp) if strip else None)
            panel_letter(o["panel_map"], 0.0, H - mt if cb_where == "right" else H - 0.5)
            panel_letter(o["panel_profile"], 0.0, mb + hp)
        elif content == "both":
            wl = W * o["map_share"]
            extra_r = cb_right if cb_where == "right" else 0.0
            extra_t = cb_top if cb_where == "top" else 0.0
            box = fit_box(ml, mb, wl - ml - extra_r - (0.0 if extra_r else mr), H - mb - mt - extra_t)
            axes["map"] = draw_map(*box, cb_where, x_labels=True)
            axes["profile"] = draw_profile(wl + ml, mb, W - wl - ml - mr, H - mb - mt)
            panel_letter(o["panel_map"], 0.0, H - 0.5)
            panel_letter(o["panel_profile"], wl, H - 0.5)
        elif with_map:
            extra_r = cb_right if cb_where == "right" else 0.0
            extra_t = cb_top if cb_where == "top" else 0.0
            box = fit_box(ml, mb, W - ml - extra_r - (0.0 if extra_r else mr), H - mb - mt - extra_t)
            axes["map"] = draw_map(*box, cb_where, x_labels=True)
            panel_letter(o["panel_map"], 0.0, H - 0.5)
        elif with_prof:
            axes["profile"] = draw_profile(ml, mb, W - ml - mr, H - mb - mt)
            panel_letter(o["panel_profile"], 0.0, H - 0.5)

    for key in ("label_depth", "label_position", "label_profile", "label_colorbar", "panel_map", "panel_profile"):
        if has_unsupported_glyphs(o[key]):
            notes.append(("図の文字に日本語が含まれています。同梱フォントには日本語の字形がないので、英数字で書いてください。",
                          "A label contains characters the bundled fonts cannot draw (e.g. Japanese). Use Latin text."))
            break
    fig._rmap_axes = axes      # for tests and checks
    return fig, style, notes


def text_overflow(fig) -> list[str]:
    """Parts of the figure that reach outside the canvas (so a label is cut off). Empty list = everything fits.

    Each entry is 'left', 'right', 'bottom' or 'top' with the overshoot in mm.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    width, height = canvas.get_width_height()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes] + [t.get_window_extent(renderer) for t in fig.texts if t.get_text().strip()]
    boxes = [b for b in boxes if b is not None and np.all(np.isfinite(b.extents))]
    if not boxes:
        return []
    mm = 25.4 / fig.dpi
    over = {"left": -min(b.x0 for b in boxes), "bottom": -min(b.y0 for b in boxes),
            "right": max(b.x1 for b in boxes) - width, "top": max(b.y1 for b in boxes) - height}
    return [f"{side} {v * mm:.1f} mm" for side, v in over.items() if v > 0.5]


def colour_hex(value: str) -> str:
    return to_hex(value).upper()
