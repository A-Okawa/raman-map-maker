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
    m, _ = synthetic(nx=40, ny=12, noise=2.0, seed=11, shift_near=3.5, decay=6.0, empty_cols=2)
    m.meta.update(file=filename, n_columns=40, n_rows=12, step_x_um=1.3, step_y_um=1.3, scan_type="StreamLine", laser_nm=532.0,
                  software="test", x_range=[700.0, 998.2], x_unit="1/cm")
    m.meta.update(rc.input_checks(m.x, m.spectra, m.col, m.row, m.xpos, m.ypos))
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


def _qc(at):
    box = next(e for e in at.expander if e.label.startswith("QC Report"))
    return box.label.split("— ")[1], box


def test_qc_report_panel():
    at = _app()
    assert _qc(at)[1].dataframe[0].value.set_index("項目").loc["波数ドリフト（確認用バンド）", "判定"] == "NOT EVALUATED"    # the default check band is not in this map
    assert _qc(at)[0] == "NOT EVALUATED"
    _by_key(at.selectbox, "check_band").set_value("Yb2Si2O7 (905-940)")
    at.run()
    assert not at.exception, at.exception
    grade, box = _qc(at)                                   # line averaging: the fit-recipe check runs by itself
    table = box.dataframe[0].value
    assert list(table.columns)[2] == "判定" and len(table) == 10
    assert "NOT EVALUATED" not in set(table["判定"]), table[["項目", "判定"]]
    assert grade in ("PASS", "CAUTION", "WARNING"), grade
    assert grade == max(table["判定"], key=["PASS", "CAUTION", "WARNING", "FAIL"].index)        # the worst single grade

    _by_key(at.radio, "mode").set_value("pixel")           # every point: the check is on request, so it is not evaluated
    at.run()
    assert not at.exception, at.exception
    grade, box = _qc(at)
    table = box.dataframe[0].value
    row = table[table["項目"] == "フィット条件への依存"].iloc[0]
    assert row["判定"] == "NOT EVALUATED" and grade in ("NOT EVALUATED", "WARNING", "FAIL") and grade != "PASS"

    _by_key(at.radio, "mode").set_value("line")
    at.run()
    _by_key(at.number_input, "w_refn").set_value(1000)     # a warning level set by the user is used
    at.run()
    assert not at.exception, at.exception
    grade, box = _qc(at)
    table = box.dataframe[0].value
    assert table[table["項目"] == "基準領域"].iloc[0]["判定"] == "WARNING" and grade == "WARNING"
    assert table[table["項目"] == "合否のしきい値の根拠"].iloc[0]["判定"] == "CAUTION"            # changed by hand

    _by_key(at.radio, "lang_radio").set_value("English")
    at.run()
    assert not at.exception, at.exception
    assert list(_qc(at)[1].dataframe[0].value.columns)[2] == "Grade"


def test_custom_band_gets_provisional_limits():
    at = _app()
    _by_key(at.selectbox, "preset").set_value("Yb2Si2O7 (905-940)")
    at.run()
    assert not at.exception, at.exception
    fmin = next(w for w in at.number_input if str(w.key).startswith("q_fmin_"))
    fmax = next(w for w in at.number_input if str(w.key).startswith("q_fmax_"))
    assert abs(fmin.value - 3.6) < 1e-6 and abs(fmax.value - 17.5) < 1e-6          # 2 channels of 1.8 cm-1; half of the 35 cm-1 window
    table = _qc(at)[1].dataframe[0].value
    assert table[table["項目"] == "合否のしきい値の根拠"].iloc[0]["判定"] == "CAUTION"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
