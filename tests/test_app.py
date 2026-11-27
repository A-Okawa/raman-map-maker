"""Runs the whole app without a browser (Streamlit AppTest) on a synthetic map.  Run:  python tests/test_app.py

read_wdf is replaced by a function that returns the synthetic map, so no measured file is needed.
"""
import os
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")

import rmap_core as rc
import rmap_figure as rf
from test_core import synthetic


def _fake_read(data, filename="map.wdf"):
    m, _ = synthetic(nx=24, ny=12, noise=2.0, seed=11, shift_near=3.5, decay=6.0, empty_cols=2)
    m.meta.update(file=filename, n_columns=24, n_rows=12, step_x_um=1.3, step_y_um=1.3, scan_type="StreamLine", laser_nm=532.0,
                  software="test", x_range=[700.0, 998.2])
    return m


def _app():
    from streamlit.testing.v1 import AppTest
    handle = tempfile.NamedTemporaryFile(suffix=".wdf", delete=False)
    handle.write(b"WDF1 synthetic")
    handle.close()
    os.environ["RAMAN_MAP_FILE"] = handle.name
    rc.read_wdf = _fake_read
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def _by_key(items, key):
    return next(w for w in items if w.key == key)


def test_figure_settings_follow_the_widgets():
    at = _app()
    saved = at.session_state["_fig_saved"]
    assert saved["content"] == "both" and saved["layout"] == "stack" and saved["width_mm"] == 88.0      # line averaging is the start
    assert saved == rf.figure_options(saved)

    _by_key(at.text_input, "fig_label_profile").set_value("SiC TO shift (cm^{-1})")
    _by_key(at.text_input, "fig_panel_map").set_value("b")
    _by_key(at.checkbox, "fig_y_auto").set_value(False)
    at.run()
    assert not at.exception, at.exception
    _by_key(at.number_input, "fig_y_max").set_value(5.0)
    at.run()
    assert not at.exception, at.exception
    saved = at.session_state["_fig_saved"]
    assert saved["label_profile"] == "SiC TO shift (cm^{-1})" and saved["panel_map"] == "b" and saved["y_auto"] is False and saved["y_max"] == 5.0
    assert not [w.value for w in at.warning if "outside the figure" in w.value or "はみ出して" in w.value]

    # the colour-bar label and colour map follow the quantity while they are untouched ...
    _by_key(at.selectbox, "fig_quantity").set_value("fwhm")
    at.run()
    assert not at.exception, at.exception
    saved = at.session_state["_fig_saved"]
    assert saved["label_colorbar"] == rf.QUANTITY_LABELS["fwhm"] and saved["cmap"] == "viridis"
    # ... and stay once edited
    _by_key(at.text_input, "fig_label_colorbar").set_value("Width (cm^{-1})")
    at.run()
    _by_key(at.selectbox, "fig_quantity").set_value("shift")
    at.run()
    assert not at.exception, at.exception
    saved = at.session_state["_fig_saved"]
    assert saved["label_colorbar"] == "Width (cm^{-1})" and saved["cmap"] == "RdBu_r"


def test_every_averaging_mode_and_language():
    at = _app()
    for mode in ("pixel", "bin", "line"):
        _by_key(at.radio, "mode").set_value(mode)
        at.run()
        assert not at.exception, (mode, at.exception)
        for content in ("map", "profile", "both"):
            _by_key(at.selectbox, "fig_content").set_value(content)
            at.run()
            assert not at.exception, (mode, content, at.exception)
        for layout in ("side", "stack"):
            _by_key(at.selectbox, "fig_layout").set_value(layout)
            at.run()
            assert not at.exception, (mode, layout, at.exception)
    _by_key(at.radio, "lang_radio").set_value("English")
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["_fig_saved"]["layout"] == "stack"        # the choices survive the reruns


def test_japanese_label_gives_a_warning_not_an_error():
    at = _app()
    _by_key(at.text_input, "fig_label_depth").set_value("表面からの深さ (µm)")
    at.run()
    assert not at.exception, at.exception
    assert any("日本語" in w.value for w in at.warning)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
