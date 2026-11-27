"""Checks of the paper figure (rmap_figure) on a synthetic map.  Run:  python tests/test_figure.py"""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rmap_core as rc
import rmap_figure as rf
from figure_style import export_figure, register_bundled_fonts
from test_core import synthetic

register_bundled_fonts()


def build(mode="line", noise=6.0, ny=12):
    m, _ = synthetic(nx=24, ny=ny, noise=noise, seed=7, shift_near=3.5, decay=6.0, empty_cols=2)
    bx, by = {"line": (1, 0), "pixel": (1, 1), "bin": (1, 4)}[mode]
    b, _ = rc.bin_map(m, bx, by)
    j = rc.judge(rc.fit_map(b, 770, 822), 770, 822, channel=1.8)
    surface = 1.3 * 1.5
    depth = rc.depth_of(b, "x", surface, 1)
    prof, info = rc.profile(b, j, "x", surface, 1, 18.0)
    j["depth_um"], j["shift"] = depth, j["centre"] - info["ref_mean"]
    return rf.figure_data(b, j, prof, info, "x", depth, 18.0, mode == "line")


def texts(fig):
    import matplotlib.text
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text()]


def test_options_are_checked():
    o = rf.figure_options({"width_mm": 1e9, "font_pt": "big", "content": "nonsense", "color": "red", "error_bars": "yes",
                           "label_depth": "Depth (µm)", "unknown": 1, "x_step": float("nan"), "layout": "side"})
    assert o["width_mm"] == rf.FIG_BOUNDS["width_mm"][1]
    assert o["font_pt"] == rf.FIG_DEFAULTS["font_pt"] and o["content"] == "both" and o["color"] == rf.FIG_DEFAULTS["color"]
    assert o["error_bars"] is True and o["x_step"] == 0.0 and "unknown" not in o
    assert o["label_depth"] == "Depth (µm)" and o["layout"] == "side"
    assert rf.figure_options(json.loads(json.dumps(rf.FIG_DEFAULTS))) == rf.FIG_DEFAULTS      # survives a JSON round trip


def test_labels_are_used_and_empty_ones_left_out():
    d = build("line")
    fig, _, notes = rf.draw(d, {"label_depth": "Depth, <i>d</i> (µm)", "label_profile": "SiC TO shift (cm^{-1})", "label_colorbar": "Δ<i>ω</i> (cm^{-1})",
                                "panel_map": "b", "panel_profile": "c"})
    t = " | ".join(texts(fig))
    assert "SiC TO shift" in t and "mathit{d}" in t and "mathit{ω}" in t and "^{" in t, t
    assert sum(x in ("b", "c") for x in texts(fig)) == 2
    assert not notes and rf.text_overflow(fig) == []
    fig, _, _ = rf.draw(d, {"label_depth": "", "label_profile": "", "label_colorbar": ""})
    assert not any("Depth" in x or "Shift" in x for x in texts(fig))


def test_strip_and_profile_share_the_depth_axis():
    fig, _, _ = rf.draw(build("line"), {"content": "both", "layout": "stack"})
    a, b = fig._rmap_axes["map"], fig._rmap_axes["profile"]
    pa, pb = a.get_position(), b.get_position()
    assert abs(pa.x0 - pb.x0) < 1e-9 and abs(pa.x1 - pb.x1) < 1e-9
    assert a.get_xlim() == b.get_xlim()
    assert pa.y0 > pb.y1                                           # strip above the profile
    assert abs(pa.height * fig.get_size_inches()[1] * 25.4 - rf.FIG_DEFAULTS["strip_mm"]) < 1e-6


def test_size_ranges_and_square_pixels():
    d = build("pixel", noise=1.0)
    opts = {"layout": "side", "width_mm": 180, "height_mm": 70, "x_auto": False, "x_min": 0, "x_max": 20, "x_step": 5,
            "y_auto": False, "y_min": -1, "y_max": 5, "y_step": 1, "c_auto": False, "c_min": -4, "c_max": 4}
    fig, style, notes = rf.draw(d, opts)
    assert not notes, notes
    assert np.allclose(fig.get_size_inches() * 25.4, (180, 70))
    m, p = fig._rmap_axes["map"], fig._rmap_axes["profile"]
    assert m.get_xlim() == (0, 20) and p.get_xlim() == (0, 20) and p.get_ylim() == (-1, 5)
    assert [t for t in p.get_yticks() if -1 <= t <= 5] == [-1, 0, 1, 2, 3, 4, 5]
    im = m.images[-1]
    assert (im.norm.vmin, im.norm.vmax) == (-4, 4)
    box = m.get_position()
    w_mm, h_mm = box.width * 180, box.height * 70
    (x0, x1), (y0, y1) = m.get_xlim(), m.get_ylim()
    assert abs(w_mm / (x1 - x0) - h_mm / (y1 - y0)) < 1e-6          # the same mm per µm on both axes
    from PIL import Image
    import io
    png = Image.open(io.BytesIO(export_figure(fig, "png", 300, style)))
    assert abs(png.width - 180 / 25.4 * 300) <= 1 and abs(png.height - 70 / 25.4 * 300) <= 1
    for fmt, head in (("pdf", b"%PDF"), ("svg", b"<?xml"), ("tiff", b"II")):
        assert export_figure(fig, fmt, 300, style)[:len(head)] == head


def test_every_layout_fits_the_canvas():
    for mode in ("line", "pixel", "bin"):
        d = build(mode, noise=6.0 if mode == "line" else 1.5, ny=24)
        for content in ("both", "map", "profile"):
            for layout in ("stack", "side"):
                for cb in ("auto", "right", "top"):
                    for font in (6.0, 8.0):
                        w, h = (180.0, 75.0) if (content == "both" and layout == "side") else (88.0, 120.0 if mode != "line" else 75.0)
                        fig, _, notes = rf.draw(d, {"content": content, "layout": layout, "colorbar": cb, "font_pt": font, "width_mm": w, "height_mm": h,
                                                    "panel_map": "a", "panel_profile": "b"})
                        assert rf.text_overflow(fig) == [], (mode, content, layout, cb, font, rf.text_overflow(fig))
                        assert not notes, (mode, content, layout, cb, notes)


def test_notes_for_what_cannot_be_drawn():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, notes = rf.draw(build("line"), {"label_depth": "表面からの深さ (µm)"})
    assert any("Japanese" in en for _, en in notes)
    _, _, notes = rf.draw(build("pixel", 1.0), {"layout": "stack", "width_mm": 88, "height_mm": 60})
    assert any("square pixels" in en for _, en in notes)
    _, _, notes = rf.draw(build("line"), {"x_auto": False, "x_min": 10, "x_max": 5})
    assert any("Depth range" in en for _, en in notes)


def test_cut_off_text_is_reported():
    # a map only 12 rows tall: its y label is longer than the axis and runs past the top edge
    fig, _, _ = rf.draw(build("pixel", 1.5), {"layout": "stack", "colorbar": "right", "font_pt": 8.0, "width_mm": 88, "height_mm": 120})
    assert any(c.startswith("top") for c in rf.text_overflow(fig))
    fig, _, _ = rf.draw(build("line"), {"margin_auto": False, "margin_left": 2.0})
    assert any(c.startswith("left") for c in rf.text_overflow(fig))


def test_failed_points_are_not_coloured():
    d = build("pixel", noise=8.0)
    assert 0 < d.ok.mean() < 1
    fig, _, _ = rf.draw(d, {"content": "map"})
    z = np.ma.filled(fig._rmap_axes["map"].images[-1].get_array(), np.nan)
    assert int(np.isfinite(z).sum()) == int(d.ok.sum())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
