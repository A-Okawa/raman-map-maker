"""Raman Map Maker - fit one band at every point of a Renishaw WiRE map, with checks at every step.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import rmap_core as rc
import rmap_figure as rf
import rmap_qc as rq
from figure_style import export_figure, register_bundled_fonts

APP_VERSION = "0.5.0"
LAST_UPDATED = "2026-11-27"
FAIL_GREY = "#C8C8C8"
INK = "#1a1a1a"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"

st.set_page_config(page_title="Raman Map Maker", page_icon="🗺️", layout="wide")
register_bundled_fonts()


def _wide(function):
    parameters = inspect.signature(function).parameters
    if "width" in parameters and "int" not in str(parameters["width"].annotation):
        return {"width": "stretch"}
    if "use_container_width" in parameters:
        return {"use_container_width": True}
    return {}


WIDE_BUTTON, WIDE_DOWNLOAD, WIDE_CHART, WIDE_TABLE = _wide(st.button), _wide(st.download_button), _wide(st.plotly_chart), _wide(st.dataframe)
NO_ARROW = {"delta_color": "off", **({"delta_arrow": "off"} if "delta_arrow" in inspect.signature(st.metric).parameters else {})}

_lang = st.sidebar.radio("🌐 Language / 言語", ["日本語", "English"], horizontal=True, key="lang_radio")
EN = _lang == "English"


def ui(ja, en):
    return en if EN else ja


# ============================================================================== optional password (same as Raman Maker)
def check_password():
    if st.session_state.get("authenticated"):
        return True
    try:
        pwd = st.secrets.get("password", "") if st.secrets.load_if_toml_exists() else ""
    except Exception:
        pwd = ""
    if not pwd:
        return True
    st.title("Raman Map Maker")
    entered = st.text_input(ui("パスワード", "Password"), type="password")
    if st.button(ui("ログイン", "Log in")):
        if entered == pwd:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error(ui("パスワードが違います。", "Wrong password."))
    return False


if not check_password():
    st.stop()


# ============================================================================== cached computation
@st.cache_data(show_spinner=False, max_entries=4)
def load_map(data: bytes, name: str):
    rmap = rc.read_wdf(data, name)
    spikes = rc.find_spikes(rmap.spectra)
    return rmap, spikes


@st.cache_data(show_spinner=False, max_entries=24)
def fit_band(_rmap, _spikes, digest: str, lo: float, hi: float, bx: int, by: int, repair: bool):
    """Binned map + its fits (not yet judged). '_'-arguments are identified by 'digest'."""
    clean = rc.repair_spikes(_rmap.spectra, _spikes) if repair else _rmap.spectra
    flag = _spikes[:, (_rmap.x >= lo) & (_rmap.x <= hi)].any(axis=1)
    binned, bflag = rc.bin_map(_rmap, bx, by, clean, flag)
    bar = st.progress(0.0, text=ui("フィット中…", "Fitting…"))
    fits = rc.fit_map(binned, lo, hi, progress=lambda f: bar.progress(f, text=ui("フィット中…", "Fitting…")))
    bar.empty()
    return binned, fits, bflag


@st.cache_data(show_spinner=False, max_entries=16)
def run_residual_check(_x, _judged, digest: str, key: tuple):
    return rc.residual_check(_x, _judged, key[0], key[1])


@st.cache_data(show_spinner=False, max_entries=8)
def guess(_rmap, _spikes, digest: str, lo: float, hi: float):
    return rc.guess_geometry(_rmap, lo, hi, rc.repair_spikes(_rmap.spectra, _spikes))


@st.cache_data(show_spinner=False, max_entries=8)
def run_method_check(_binned, _judged, digest: str, key: tuple):
    lo, hi, axis, surface, direction, ref_from, d_from, d_to = key[:8]
    return rc.method_check(_binned, _judged, lo, hi, _binned.spectra, axis, surface, direction, ref_from, None, d_from, d_to)


# ============================================================================== sidebar: data
st.sidebar.caption(f"Raman Map Maker {APP_VERSION} · {LAST_UPDATED}")
st.sidebar.header(ui("① データ", "① Data"))
upload = st.sidebar.file_uploader(ui("Renishaw WiRE のマップ (.wdf)", "Renishaw WiRE map (.wdf)"), type=["wdf"])
data, name = None, ""
if upload is not None:
    data, name = upload.getvalue(), upload.name
elif os.environ.get("RAMAN_MAP_FILE") and os.path.isfile(os.environ["RAMAN_MAP_FILE"]):   # local start with a file
    name = os.path.basename(os.environ["RAMAN_MAP_FILE"])
    with open(os.environ["RAMAN_MAP_FILE"], "rb") as fh:
        data = fh.read()

st.title("Raman Map Maker")
if data is None:
    st.markdown(ui(
        "Renishaw WiRE のラマンマップ（.wdf）を読み込み、全点で 1 本のバンドをフィットして、位置・シフトのマップと深さプロファイルを作ります。\n\n"
        "- フィット: Lorentz 関数＋直線ベースライン（点測定の解析と同じ）\n"
        "- すべての点に合否と理由が付き、除外した点は数と理由が残ります\n"
        "- マップの点をクリックすると、その点の生スペクトルとフィットを確認できます\n\n"
        "左のサイドバーから .wdf を選んでください。",
        "Reads a Renishaw WiRE Raman map (.wdf), fits one band at every point and makes maps of position/shift and a depth profile.\n\n"
        "- Fit: Lorentzian + linear baseline (same as for the point measurements)\n"
        "- Every point gets a verdict and a reason; excluded points are counted and listed\n"
        "- Click a point on the map to check its raw spectrum and fit\n\n"
        "Choose a .wdf file in the sidebar."))
    st.stop()

try:
    rmap, spikes = load_map(data, name)
except rc.MapReadError as exc:
    st.error(str(exc))
    st.stop()
digest = hashlib.sha1(data).hexdigest()[:16]
meta = rmap.meta
if st.session_state.get("_digest") != digest:          # a new file: forget the choices tied to the old one
    for k in ("sel", "_last_event", "axis", "direction", "surface", "ref_from", "win_to", "_geom_for"):
        st.session_state.pop(k, None)
    st.session_state["_digest"] = digest

st.sidebar.caption(ui(
    f"{meta['n_columns']} × {meta['n_rows']} 点（{meta['n_spectra']} 本）、ステップ {meta['step_x_um']:g} × {meta['step_y_um']:g} µm、"
    f"{meta['scan_type']}、{meta['laser_nm']:.0f} nm、1 チャンネル {meta['channel_cm1']:.2f} cm⁻¹",
    f"{meta['n_columns']} × {meta['n_rows']} points ({meta['n_spectra']} spectra), step {meta['step_x_um']:g} × {meta['step_y_um']:g} µm, "
    f"{meta['scan_type']}, {meta['laser_nm']:.0f} nm, {meta['channel_cm1']:.2f} cm⁻¹ per channel"))

# ============================================================================== sidebar: band and averaging
st.sidebar.header(ui("② バンドとフィット", "② Band and fit"))
preset = st.sidebar.selectbox(ui("バンド", "Band"), list(rc.BAND_PRESETS) + [ui("手入力", "custom")], key="preset")
p_lo, p_hi = rc.BAND_PRESETS.get(preset, (770.0, 822.0))
c1, c2 = st.sidebar.columns(2)
custom = preset not in rc.BAND_PRESETS
lo = c1.number_input(ui("窓の下限 (cm⁻¹)", "Window from (cm⁻¹)"), value=p_lo, step=1.0, disabled=not custom, key=f"lo_{preset}")
hi = c2.number_input(ui("窓の上限 (cm⁻¹)", "Window to (cm⁻¹)"), value=p_hi, step=1.0, disabled=not custom, key=f"hi_{preset}")
if not (rmap.x[0] <= lo < hi <= rmap.x[-1]) or hi - lo < 8 * meta["channel_cm1"]:
    st.error(ui("フィットの窓がデータの範囲外か、狭すぎます。", "The fit window is outside the data or too narrow."))
    st.stop()
repair = st.sidebar.checkbox(ui("宇宙線スパイクを補間で除く", "Remove cosmic-ray spikes by interpolation"), value=True, key="repair",
                             help=ui(f"このファイルで見つかったスパイク: {int(spikes.sum())} チャンネル（{int(spikes.any(axis=1).sum())} 点）。窓内にスパイクがあった点は警告が付きます。",
                                     f"Spikes found in this file: {int(spikes.sum())} channels ({int(spikes.any(axis=1).sum())} points). Points with a spike inside the window carry a warning."))

geom = guess(rmap, spikes, digest, float(lo), float(hi))
if st.session_state.get("_geom_for") != (digest,):
    st.session_state.update(axis=geom["axis"], direction=geom["direction"], surface=geom["surface_um"],
                            ref_from=float(round(0.6 * geom["depth_max_um"], 1)), win_to=float(round(min(10.0, 0.25 * geom["depth_max_um"]), 1)))
    st.session_state["_geom_for"] = (digest,)

st.sidebar.header(ui("③ 平均（S/N を上げる）", "③ Averaging (to raise S/N)"))
MODES = ["line", "pixel", "bin"]
mode = st.sidebar.radio(ui("フィットする単位", "What to fit"), MODES, key="mode", format_func=lambda m: {
    "line": ui("同じ深さの 1 列を平均（深さプロファイル用）", "average each line of equal depth (for the depth profile)"),
    "pixel": ui("各点をそのまま（1 × 1）", "every point as measured (1 × 1)"),
    "bin": ui("まとめる点数を指定", "choose how many points to average")}[m])
axis = st.session_state["axis"]
if mode == "line":
    bx, by = (1, 0) if axis == "x" else (0, 1)
elif mode == "pixel":
    bx, by = 1, 1
else:
    c1, c2 = st.sidebar.columns(2)
    bx = int(c1.number_input(ui("X 方向の点数", "points along X"), 1, meta["n_columns"], 1, key="bx"))
    by = int(c2.number_input(ui("Y 方向の点数", "points along Y"), 1, meta["n_rows"], 4, key="by"))

binned, fits, bflag = fit_band(rmap, spikes, digest, float(lo), float(hi), bx, by, repair)
if st.session_state.get("_bin_for") != (bx, by):       # point numbers change with the averaging: drop the old selection
    st.session_state.pop("sel", None)
    st.session_state["_bin_for"] = (bx, by)

# ============================================================================== sidebar: depth and reference
st.sidebar.header(ui("④ 表面と基準", "④ Surface and reference"))
c1, c2 = st.sidebar.columns(2)
c1.selectbox(ui("深さの軸", "Depth axis"), ["x", "y"], key="axis", format_func=lambda a: a.upper())
c2.selectbox(ui("表面の側", "Surface at"), [1, -1], key="direction",
             format_func=lambda d: ui("座標の小さい側", "low-coordinate end") if d == 1 else ui("座標の大きい側", "high-coordinate end"))
axis, direction = st.session_state["axis"], st.session_state["direction"]
step_d = rmap.step_x if axis == "x" else rmap.step_y
st.sidebar.number_input(ui(f"表面の位置（{axis.upper()} 座標, µm）", f"Surface position ({axis.upper()} coordinate, µm)"), step=float(step_d) / 2,
                        format="%.2f", key="surface",
                        help=ui(f"自動推定は {geom['surface_um']:.2f} µm（バンドが最初に合格する列の半ステップ手前）。±1 ステップ（{step_d:g} µm）の不確かさがあります。",
                                f"Automatic guess: {geom['surface_um']:.2f} µm (half a step before the first line where the band passes). Uncertain by ±1 step ({step_d:g} µm)."))
surface = float(st.session_state["surface"])
depth_all = rc.depth_of(binned, axis, surface, direction)
depth_max = float(depth_all.max())
st.sidebar.number_input(ui("基準領域：この深さより内側 (µm)", "Reference region: deeper than (µm)"), min_value=0.0, step=1.0, format="%.1f", key="ref_from",
                        help=ui("基準領域の合格点の平均位置を 0 として、シフトを求めます。", "The shift is the position minus the mean of the passing points in this region."))
ref_from = float(st.session_state["ref_from"])

# ============================================================================== sidebar: QC limits
qc_start, limits_provisional = rc.qc_defaults_for(preset, float(lo), float(hi), meta["channel_cm1"])
band_key = f"{preset}_{lo:g}_{hi:g}"      # the width limits start from the band's own defaults
with st.sidebar.expander(ui("⑤ 合否のしきい値", "⑤ Pass/fail limits")):
    qc = {
        "se_max": st.number_input(ui("中心の標準誤差 ≤ (cm⁻¹)", "Standard error of centre ≤ (cm⁻¹)"), 0.05, 5.0, rc.QC_DEFAULTS["se_max"], 0.05, key="q_se"),
        "snr_min": st.number_input(ui("S/N ≥", "S/N ≥"), 1.0, 100.0, rc.QC_DEFAULTS["snr_min"], 0.5, key="q_snr"),
        "fwhm_min": st.number_input(ui("半値幅 ≥ (cm⁻¹)", "FWHM ≥ (cm⁻¹)"), 0.1, 100.0, float(min(max(qc_start["fwhm_min"], 0.1), 100.0)), 0.5, key=f"q_fmin_{band_key}"),
        "fwhm_max": st.number_input(ui("半値幅 ≤ (cm⁻¹)", "FWHM ≤ (cm⁻¹)"), 1.0, 500.0, float(min(max(qc_start["fwhm_max"], 1.0), 500.0)), 0.5, key=f"q_fmax_{band_key}"),
        "edge_margin": st.number_input(ui("窓の端からの余裕 (cm⁻¹)", "Margin from window edge (cm⁻¹)"), 0.0, 20.0, rc.QC_DEFAULTS["edge_margin"], 0.5, key="q_edge"),
        "argmax_diff_max": st.number_input(ui("警告：中心と最大点の差 > (cm⁻¹)", "Warn: centre vs highest point > (cm⁻¹)"), 0.1, 20.0, rc.QC_DEFAULTS["argmax_diff_max"], 0.1, key="q_arg"),
    }
    if limits_provisional:
        st.caption(ui("このバンドの半値幅の初期値は暫定です（下限 2 チャンネル、上限 窓幅の半分）。測定データで確かめた値ではありません。ほかの初期値は SiC TO の点測定で使った値です。S/N = フィットの高さ ÷ 残差の標準偏差。",
                      "For this band the width limits are provisional (2 channels to half the window); they were not checked against data. The other defaults are those used for the SiC TO point measurements. S/N = fitted height ÷ SD of the residual."))
    else:
        st.caption(ui("初期値は点測定の検証で使った値です。S/N = フィットの高さ ÷ 残差の標準偏差。",
                      "Defaults are those used for the point measurements. S/N = fitted height ÷ SD of the residual."))
    st.markdown(ui("**マップ全体の警告の目安（暫定値）**", "**Map-level warning levels (provisional)**"))
    warn_set = {
        "pass_rate_low": st.number_input(ui("合格率 ≥ (%)", "Pass rate ≥ (%)"), 0.0, 100.0, 100 * rc.WARN_DEFAULTS["pass_rate_low"], 5.0, key="w_rate") / 100.0,
        "matrix_drift": st.number_input(ui("確認用バンドの変化 < (cm⁻¹)", "Change of the check band < (cm⁻¹)"), 0.05, 10.0, rc.WARN_DEFAULTS["matrix_drift"], 0.05, key="w_drift"),
        "method_spread": st.number_input(ui("フィット条件による差 ≤ (cm⁻¹)", "Difference between fit recipes ≤ (cm⁻¹)"), 0.05, 10.0, rc.WARN_DEFAULTS["method_spread"], 0.05, key="w_method"),
        "ref_n_warn": int(st.number_input(ui("基準領域の合格点 ≥", "Passing points in the reference region ≥"), 2, 1000, rc.WARN_DEFAULTS["ref_n_warn"], 1, key="w_refn")),
        "resid_p": st.number_input(ui("残差の構造：有意水準 p", "Residual structure: significance level p"), 0.001, 0.5, rc.WARN_DEFAULTS["resid_p"], 0.01, format="%.3f", key="w_residp",
                                   help=ui("残差の隣接相関が、雑音だけの模擬スペクトルより高いかを片側検定します。p がこの値を下回ると CAUTION です。0.05 は慣例の水準です。",
                                           "One-sided test of whether the residuals are more correlated than in simulated noise-only spectra. Below this p the item is CAUTION. 0.05 is the conventional level.")),
    }
    st.caption(ui("これらは経験的な目安で、確立した基準ではありません。変更した値は設定 JSON と QC レポートに記録されます。",
                  "These are rules of thumb, not established criteria. Changed values are recorded in the settings JSON and the QC report."))
    check_name = st.selectbox(ui("ドリフト確認用のバンド", "Band for the drift check"), [k for k in rc.BAND_PRESETS if k != preset], key="check_band",
                              index=min(1, len(rc.BAND_PRESETS) - 2) if preset.startswith("SiC") else 0)

judged = rc.judge(fits, lo, hi, qc, spike_in_window=bflag, channel=meta["channel_cm1"], spikes_repaired=repair)
prof, info = rc.profile(binned, judged, axis, surface, direction, ref_from)
judged["depth_um"] = depth_all
judged["shift"] = judged["centre"] - info["ref_mean"]
summary = rc.profile_summary(prof, info)
st.session_state.setdefault("win_to", 10.0)

# check band: same binning, own window
c_lo, c_hi = rc.BAND_PRESETS[check_name]
_, cfits, _ = fit_band(rmap, spikes, digest, float(c_lo), float(c_hi), bx, by, repair)
cjudged = rc.judge(cfits, c_lo, c_hi, {**qc, "fwhm_min": rc.CHECK_BAND_FWHM[0], "fwhm_max": rc.CHECK_BAND_FWHM[1]}, channel=meta["channel_cm1"])
drift = rc.drift_check(cjudged)
drift["order_vs_depth"] = rc.order_vs_depth(binned, axis)

win_to = float(st.session_state["win_to"])
method_key = (float(lo), float(hi), axis, surface, direction, ref_from, 0.0, win_to, bx, by, repair, tuple(sorted(qc.items())))
method = st.session_state.get("_method") if st.session_state.get("_method_key") == method_key else None
method_auto = False
if method is None and mode == "line" and int(judged["ok"].sum()) > 0:
    # line averaging gives a few tens of spectra, so the fit-recipe check costs little: run it without being asked
    method = run_method_check(binned, judged, digest, method_key)
    st.session_state["_method"], st.session_state["_method_key"] = method, method_key
    method_auto = True
warnings = rc.build_warnings(judged, drift, method, info, binned.meta, warn_set)

limits_changed = any(abs(float(qc[k]) - float(qc_start[k])) > 1e-9 for k in qc_start) or any(
    abs(float(warn_set[k]) - float(rc.WARN_DEFAULTS[k])) > 1e-9 for k in warn_set)
spike_flag = np.zeros(len(judged), bool) if bflag is None else np.asarray(bflag, bool)
spike_info = dict(n_channels=int(spikes.sum()), n_spectra=int(spikes.any(axis=1).sum()), n_fitted_in_window=int(spike_flag.sum()),
                  n_passing_in_window=int((spike_flag & judged["ok"].to_numpy()).sum()), repaired=bool(repair))
resid = run_residual_check(binned.x, judged, digest, (float(lo), float(hi), bx, by, repair, tuple(sorted(qc.items())))) if int(judged["ok"].sum()) else None
qc_items = rq.build(binned.meta, judged, info, drift, method, spike_info, preset, check_name, limits_provisional, limits_changed, warn_set, resid)
qc_overall = rq.overall(qc_items)


# ============================================================================== helpers for the map
def map_axes():
    """Plot coordinates: depth along the depth axis, position (from the map's first line) along the other."""
    other = binned.ypos if axis == "x" else binned.xpos
    other = other - other.min()
    return depth_all, other


def grid_for_plot(values):
    """2-D array [other, depth] sorted so that depth increases to the right, plus the axis values."""
    return rf.grid(*map_axes(), values)


QUANTITIES = {
    "shift": (ui("シフト (cm⁻¹)", "Shift (cm⁻¹)"), "Shift (cm$^{-1}$)"),
    "centre": (ui("中心位置 (cm⁻¹)", "Band position (cm⁻¹)"), "Band position (cm$^{-1}$)"),
    "fwhm": (ui("半値幅 (cm⁻¹)", "FWHM (cm⁻¹)"), "FWHM (cm$^{-1}$)"),
    "height": (ui("高さ (counts)", "Height (counts)"), "Height (counts)"),
    "snr": ("S/N", "S/N"),
    "se": (ui("中心の標準誤差 (cm⁻¹)", "Standard error of centre (cm⁻¹)"), "Standard error (cm$^{-1}$)"),
}
REASON_COLORS = {"ok": "#2E8B57", "low_snr": "#9E9E9E", "se_large": "#E69F00", "fwhm_out": "#CC79A7", "edge": "#D55E00",
                 "no_fit": "#4D4D4D", "spike": "#56B4E9"}


def reason_text(code):
    if code == "":
        return ui("合格", "pass")
    ja, en = rc.REASON_LABELS.get(code, (code, code))
    return en if EN else ja


# ============================================================================== top: status
n_ok, n_all = int(judged["ok"].sum()), len(judged)
m1, m2, m3, m4 = st.columns(4)
m1.metric(ui("合格した点", "Points that pass"), f"{n_ok} / {n_all}", f"{n_ok / n_all:.0%}", **NO_ARROW)
m2.metric(ui("基準の位置", "Reference position"), f"{info['ref_mean']:.2f} cm⁻¹" if info["ref_n"] else "–",
          ui(f"{info['ref_n']} 点、SD {info['ref_sd']:.2f}", f"{info['ref_n']} points, SD {info['ref_sd']:.2f}") if info["ref_n"] > 1 else None, **NO_ARROW)
wm = rc.window_mean(binned, judged, axis, surface, direction, 0.0, win_to, info["ref_mean"])
m3.metric(ui(f"深さ 0–{win_to:g} µm の平均シフト", f"Mean shift, depth 0–{win_to:g} µm"),
          f"{wm['shift']:+.2f} cm⁻¹" if wm["n"] else "–",
          (f"± {wm['ci95']:.2f} (95% CI, n = {wm['n']})" if wm["n"] > 1 else None), **NO_ARROW)
m4.metric(ui("警告", "Warnings"), str(len(warnings)))
for level, ja, en in warnings:
    (st.error if level == "error" else st.warning)(en if EN else ja)

QC_TEXT = {
    rq.PASS: ui("必須の確認項目はすべて基準を満たしています。", "Every required check meets its criterion."),
    rq.CAUTION: ui("注意事項があります。数値は使えますが、内容を確認してください。", "There are points to be aware of. The numbers can be used; read the notes."),
    rq.WARNING: ui("数値を使う前に、確認または再解析が必要です。", "Check or re-analyse before the numbers are used."),
    rq.FAIL: ui("品質基準を満たしていません。この数値は使えません。", "The quality criteria are not met. Do not use these numbers."),
    rq.NOT_EVALUATED: ui("必須の確認項目に未評価のものがあります。合格とは判定できません。", "A required check has not been evaluated. The result cannot be called a pass."),
}
auto_steps = [
    ui(f"スパイク：{spike_info['n_channels']} チャンネル（{spike_info['n_spectra']} 本）を検出。" + ("補間で置き換えました（一覧は「図と書き出し」の CSV）。" if repair else "置き換えていません（窓内にある点は不合格）。"),
       f"Spikes: {spike_info['n_channels']} channels in {spike_info['n_spectra']} spectra found; " + ("replaced by interpolation (list: CSV under 'Figure and export')." if repair else "not replaced (points with one in the window fail).")),
    ui(f"平均：{mode}（1 本あたり {int(binned.n_avg.min())}–{int(binned.n_avg.max())} 本を平均）。{len(judged)} 本をフィット。",
       f"Averaging: {mode} ({int(binned.n_avg.min())}–{int(binned.n_avg.max())} measured spectra per fitted spectrum); {len(judged)} spectra fitted."),
    ui(f"表面の位置：自動推定 {geom['surface_um']:.2f} µm、採用値 {surface:.2f} µm" + ("（自動推定のまま）。" if abs(surface - geom["surface_um"]) < 1e-6 else "（手で変更）。"),
       f"Surface position: automatic guess {geom['surface_um']:.2f} µm, used {surface:.2f} µm" + (" (the guess, unchanged)." if abs(surface - geom["surface_um"]) < 1e-6 else " (changed by hand).")),
    ui(f"基準領域：深さ {ref_from:g} µm 以上（初期値は最大深さの 0.6 倍）。", f"Reference region: depth ≥ {ref_from:g} µm (default: 0.6 × the largest depth)."),
    ui("不合格の点は平均から外していますが、削除はしていません（各点の CSV に理由つきで残ります）。ベースライン補正・平滑化・正規化・ドリフト補正はしていません。",
       "Failed points are left out of the means but not deleted (they stay in the per-point CSV with their reason). No baseline subtraction, smoothing, normalisation or drift correction is applied."),
]
auto_steps.append(ui(f"残差の確認：合格点の中央値のフィットから模擬スペクトルを {rc.RESIDUAL_CHECK['n_sim']} 本作って比べています（乱数のシード {rc.RESIDUAL_CHECK['seed']}、解析の数値には使いません）。",
                     f"Residual check: compared with {rc.RESIDUAL_CHECK['n_sim']} spectra simulated from the median passing fit (random seed {rc.RESIDUAL_CHECK['seed']}; not used for any reported number)."))
if method_auto or (method is not None and mode == "line"):
    auto_steps.append(ui("フィット条件の確認：1 列平均では自動で実行しています。", "Fit-recipe check: run automatically with line averaging."))
with st.expander(f"QC Report — {qc_overall}", expanded=False):
    {rq.PASS: st.success, rq.CAUTION: st.info, rq.WARNING: st.warning, rq.FAIL: st.error, rq.NOT_EVALUATED: st.info}[qc_overall](
        ui(f"総合評価：{qc_overall}。", f"Overall: {qc_overall}. ") + QC_TEXT[qc_overall])
    st.dataframe(rq.table(qc_items, EN), hide_index=True, **WIDE_TABLE)
    not_eval = [i["name_en" if EN else "name_ja"] for i in qc_items if i["grade"] == rq.NOT_EVALUATED]
    st.markdown(ui("**未評価の項目**：", "**Not evaluated**: ") + (ui("、", ", ").join(not_eval) if not_eval else ui("なし", "none")))
    st.markdown(ui("**実施した自動処理**", "**Automatic steps**") + "\n" + "\n".join(f"- {t}" for t in auto_steps))
    qc_details = [(i["name_en" if EN else "name_ja"], d) for i in qc_items for d in i["details"] if d]
    if qc_details:
        st.markdown(ui("**詳細**", "**Details**") + "\n" + "\n".join(f"- {n}: {d}" for n, d in qc_details))
    st.caption(ui("総合評価は、いちばん悪い項目で決まります（良い項目で相殺しません）。「暫定」と書いた基準は経験的な目安で、サイドバーの ⑤ で変更できます。"
                  "この評価は解析の正常終了ではなく、結果の品質についてのものです。校正（標準試料での波数の確認）は、このファイルからは評価できません。",
                  "The overall grade is that of the worst check (good checks do not offset it). Criteria marked 'provisional' are rules of thumb and can be changed under ⑤ in the sidebar. "
                  "The grade is about the quality of the result, not about the run finishing. Calibration (wavenumber check on a standard) cannot be judged from this file."))

tab_map, tab_qc, tab_prof, tab_out = st.tabs([ui("マップと確認", "Map and check"), ui("エラーの指標", "Error indicators"),
                                              ui("深さプロファイル", "Depth profile"), ui("図と書き出し", "Figure and export")])

# ============================================================================== tab 1: map + click
with tab_map:
    if st.session_state.get("sel") is None or st.session_state["sel"] >= len(judged):     # start on the first passing point
        st.session_state["sel"] = int(judged["ok"].idxmax()) if judged["ok"].any() else 0
    left, right = st.columns([1.05, 1])
    with left:
        c1, c2 = st.columns([2, 1])
        quantity = c1.selectbox(ui("表示する量", "Show"), list(QUANTITIES) + ["verdict"], key="quantity",
                                format_func=lambda q: ui("合否と理由", "verdict and reason") if q == "verdict" else QUANTITIES[q][0])
        show_failed = c2.checkbox(ui("不合格の点にも値を出す", "show values of failed points"), value=False, key="show_failed")
        d, o = map_axes()
        if quantity == "verdict":
            codes = ["ok"] + list(rc.REASONS)
            code_of = np.where(judged["ok"], "ok", judged["reason"])
            z, d_vals, o_vals, idx = grid_for_plot([codes.index(c) for c in code_of])
            scale = [[i / (len(codes) - 1), REASON_COLORS[c]] for i, c in enumerate(codes)]
            heat = go.Heatmap(z=z, x=d_vals, y=o_vals, colorscale=scale, zmin=0, zmax=len(codes) - 1, showscale=False, hoverinfo="skip")
        else:
            vals = judged[quantity].to_numpy(float).copy()
            if not show_failed:
                vals[~judged["ok"].to_numpy()] = np.nan
            z, d_vals, o_vals, idx = grid_for_plot(vals)
            finite = vals[np.isfinite(vals)]
            if quantity == "shift" and len(finite):
                lim = float(max(np.nanpercentile(np.abs(finite), 98), 0.5))
                heat = go.Heatmap(z=z, x=d_vals, y=o_vals, colorscale="RdBu_r", zmin=-lim, zmax=lim, zmid=0,
                                  colorbar=dict(title=dict(text=QUANTITIES[quantity][0], side="right"), thickness=14), hoverinfo="skip")
            else:
                heat = go.Heatmap(z=z, x=d_vals, y=o_vals, colorscale="Viridis",
                                  colorbar=dict(title=dict(text=QUANTITIES[quantity][0], side="right"), thickness=14), hoverinfo="skip")
        fig = go.Figure()
        back, *_ = grid_for_plot(np.zeros(len(judged)))      # grey under the points without a value
        fig.add_trace(go.Heatmap(z=back, x=d_vals, y=o_vals, colorscale=[[0, FAIL_GREY], [1, FAIL_GREY]], showscale=False, hoverinfo="skip"))
        fig.add_trace(heat)
        hover = [f"{ui('点', 'point')} {int(r.pixel)}<br>{ui('深さ', 'depth')} {r.depth_um:.2f} µm<br>"
                 f"{ui('中心', 'centre')} {r.centre:.2f} ± {r.se:.2f} cm⁻¹<br>S/N {r.snr:.1f}, FWHM {r.fwhm:.1f}<br>{reason_text(r.reason)}"
                 for r in judged.itertuples()]
        # Invisible markers carry the clicks. A strip (one row of averaged lines) gets several per line, so that a click
        # anywhere on the strip lands on one.
        reps = np.linspace(-0.4, 0.4, 9) if len(o_vals) == 1 else np.zeros(1)
        fig.add_trace(go.Scatter(x=np.tile(d, len(reps)), y=(o[None, :] + reps[:, None]).ravel(), mode="markers",
                                 marker=dict(size=14, color="rgba(0,0,0,0)", symbol="square"),
                                 customdata=np.tile(judged["pixel"].to_numpy(), len(reps)), hovertext=hover * len(reps), hoverinfo="text",
                                 showlegend=False, selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
        sel = st.session_state.get("sel")
        if sel is not None and 0 <= sel < len(judged):
            fig.add_trace(go.Scatter(x=[d[sel]], y=[o[sel]], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(size=16, symbol="square-open", color="#000000", line=dict(width=2.5))))
        fig.add_vline(x=0, line=dict(color="#000000", width=1, dash="dash"))
        if info["ref_n"]:
            fig.add_vline(x=ref_from, line=dict(color="#000000", width=1, dash="dot"))
        one_d = len(o_vals) == 1
        sx = (d_vals[1] - d_vals[0]) if len(d_vals) > 1 else step_d
        sy = (o_vals[1] - o_vals[0]) if len(o_vals) > 1 else 1.0
        fig.update_layout(height=220 if one_d else 520, margin=dict(l=10, r=10, t=10, b=10), dragmode=False, clickmode="event+select",
                          hovermode="closest", hoverdistance=-1,
                          xaxis=dict(title=ui("表面からの深さ (µm)", "Depth from surface (µm)"), constrain="domain", showgrid=False, zeroline=False,
                                     range=[d_vals[0] - sx / 2, d_vals[-1] + sx / 2]),
                          yaxis=dict(title=ui("表面に沿った位置 (µm)", "Position along surface (µm)"), showticklabels=not one_d, showgrid=False,
                                     zeroline=False, constrain="domain", range=[o_vals[0] - sy / 2, o_vals[-1] + sy / 2],
                                     **({} if one_d else dict(scaleanchor="x", scaleratio=1))), plot_bgcolor="white")
        event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="map_chart", config={"displayModeBar": False}, **WIDE_CHART)
        points = (event or {}).get("selection", {}).get("points", []) if isinstance(event, dict) or hasattr(event, "get") else []
        if points:
            signature = (points[0].get("curve_number"), points[0].get("point_index"), quantity, bx, by)
            cd = points[0].get("customdata")
            picked = int(cd[0] if isinstance(cd, (list, tuple)) else cd) if cd is not None else None
            if picked is not None and signature != st.session_state.get("_last_event"):
                st.session_state["_last_event"] = signature
                if picked != st.session_state.get("sel"):
                    st.session_state["sel"] = picked
                    st.rerun()
        st.caption(ui("破線＝表面（深さ 0）、点線＝基準領域の始まり。灰色＝不合格（値を出していない点）。点をクリックすると右にスペクトルが出ます。",
                      "Dashed line = surface (depth 0); dotted line = start of the reference region. Grey = failed (no value shown). Click a point to see its spectrum on the right."))
        if quantity == "verdict":
            st.markdown(" ".join(f"<span style='background:{REASON_COLORS[c]};color:white;padding:2px 8px;border-radius:3px;font-size:0.8rem'>"
                                 f"{reason_text('' if c == 'ok' else c)}</span>" for c in ["ok"] + list(rc.REASONS)
                                 if c == "ok" or (judged["reason"] == c).any()), unsafe_allow_html=True)

    with right:
        sel = int(st.session_state["sel"])
        failed = judged.index[~judged["ok"]].to_numpy()
        warned = judged.index[judged["warn"] != ""].to_numpy()

        def _step(pool, delta):
            if len(pool) == 0:
                return
            cur = st.session_state["sel"]
            later = pool[pool > cur] if delta > 0 else pool[pool < cur]
            st.session_state["sel"] = int((later[0] if delta > 0 else later[-1]) if len(later) else (pool[0] if delta > 0 else pool[-1]))

        b1, b2, b3, b4 = st.columns(4)
        b1.button(ui("◀ 前の点", "◀ previous"), on_click=_step, args=(judged.index.to_numpy(), -1), **WIDE_BUTTON)
        b2.button(ui("次の点 ▶", "next ▶"), on_click=_step, args=(judged.index.to_numpy(), 1), **WIDE_BUTTON)
        b3.button(ui(f"次の不合格 ▶（{len(failed)}）", f"next failed ▶ ({len(failed)})"), on_click=_step, args=(failed, 1), disabled=len(failed) == 0, **WIDE_BUTTON)
        b4.button(ui(f"次の警告 ▶（{len(warned)}）", f"next warning ▶ ({len(warned)})"), on_click=_step, args=(warned, 1), disabled=len(warned) == 0, **WIDE_BUTTON)

        r = judged.loc[sel]
        verdict = (ui("✅ 合格", "✅ pass") if r["ok"] else f"❌ {reason_text(r['reason'])}") + (
            f"　⚠️ {ui('中心と最大点が離れている', 'centre far from highest point') if 'argmax' in r['warn'] else ''}"
            f"{ui(' スパイクを補間した', ' spike repaired') if 'spike' in r['warn'] else ''}" if r["warn"] else "")
        st.markdown(f"**{ui('点', 'Point')} {sel}**　{ui('深さ', 'depth')} {r['depth_um']:.2f} µm、"
                    f"X {r['x_um']:.1f} / Y {r['y_um']:.1f} µm、{ui('平均した本数', 'spectra averaged')} {int(r['n_avg'])}　{verdict}")
        full = st.checkbox(ui("全波数範囲を表示", "show the whole spectrum"), value=False, key="full_range")
        y = binned.spectra[sel]
        pad = 25.0
        mview = np.ones(len(binned.x), bool) if full else (binned.x >= lo - pad) & (binned.x <= hi + pad)
        sp = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.04)
        sp.add_trace(go.Scatter(x=binned.x[mview], y=y[mview], mode="lines+markers", name=ui("測定", "measured"),
                                line=dict(color="#4D4D4D", width=1), marker=dict(size=4, color="#4D4D4D")), 1, 1)
        if np.isfinite(r["centre"]):
            t, yfit, ybase = rc.fit_curve(binned.x, r, lo, hi)
            sp.add_trace(go.Scatter(x=t, y=ybase, mode="lines", name=ui("ベースライン", "baseline"), line=dict(color=GREEN, width=1.2, dash="dash")), 1, 1)
            sp.add_trace(go.Scatter(x=t, y=yfit, mode="lines", name=ui("フィット", "fit"), line=dict(color=ORANGE, width=2)), 1, 1)
            mw = (binned.x >= lo) & (binned.x <= hi)
            xm = 0.5 * (lo + hi)
            model = r["height"] / (1 + ((binned.x[mw] - r["centre"]) / (r["fwhm"] / 2)) ** 2) + r["base0"] + r["base1"] * (binned.x[mw] - xm)
            sp.add_trace(go.Scatter(x=binned.x[mw], y=y[mw] - model, mode="lines+markers", name=ui("残差", "residual"), showlegend=False,
                                    line=dict(color="#4D4D4D", width=1), marker=dict(size=4)), 2, 1)
            sp.add_vline(x=r["centre"], line=dict(color=ORANGE, width=1), row=1, col=1)
            sp.add_hline(y=0, line=dict(color="#999999", width=1), row=2, col=1)
        for edge in (lo, hi):
            sp.add_vline(x=edge, line=dict(color="#999999", width=1, dash="dot"))
        if np.isfinite(info["ref_mean"]):
            sp.add_vline(x=info["ref_mean"], line=dict(color=BLUE, width=1, dash="dash"), row=1, col=1)
        sp.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08, x=0), plot_bgcolor="white")
        sp.update_xaxes(title_text=ui("ラマンシフト (cm⁻¹)", "Raman shift (cm⁻¹)"), row=2, col=1, showline=True, linecolor="#888")
        sp.update_yaxes(title_text=ui("強度 (counts)", "Intensity (counts)"), row=1, col=1, showline=True, linecolor="#888")
        sp.update_yaxes(title_text=ui("残差", "Residual"), row=2, col=1, showline=True, linecolor="#888")
        st.plotly_chart(sp, key="spec_chart", config={"displayModeBar": False}, **WIDE_CHART)
        st.caption(ui("橙の縦線＝フィットの中心、青の破線＝基準の位置、点線＝フィットの窓。残差に山や谷が残っていれば、フィットが合っていません。",
                      "Orange line = fitted centre; blue dashed line = reference position; dotted lines = fit window. A hump or dip left in the residual means the fit does not match."))

        def _row(label, value, limit, good):
            return {ui("指標", "Indicator"): label, ui("値", "Value"): value, ui("基準", "Limit"): limit,
                    ui("判定", "Result"): "–" if good is None else ("✅" if good else "❌")}

        fin = np.isfinite(r["centre"])
        table = [
            _row(ui("中心位置 (cm⁻¹)", "Band position (cm⁻¹)"), f"{r['centre']:.3f}" if fin else "–", f"{lo + qc['edge_margin']:g}–{hi - qc['edge_margin']:g}",
                 bool(fin and lo + qc["edge_margin"] <= r["centre"] <= hi - qc["edge_margin"])),
            _row(ui("中心の標準誤差 (cm⁻¹)", "Standard error of centre (cm⁻¹)"), f"{r['se']:.3f}" if np.isfinite(r["se"]) else "–", f"≤ {qc['se_max']:g}", bool(r["se"] <= qc["se_max"])),
            _row("S/N", f"{r['snr']:.1f}" if np.isfinite(r["snr"]) else "–", f"≥ {qc['snr_min']:g}", bool(r["snr"] >= qc["snr_min"])),
            _row(ui("半値幅 (cm⁻¹)", "FWHM (cm⁻¹)"), f"{r['fwhm']:.2f}" if fin else "–", f"{qc['fwhm_min']:g}–{qc['fwhm_max']:g}", bool(fin and qc["fwhm_min"] <= r["fwhm"] <= qc["fwhm_max"])),
            _row(ui("中心 − 最大点 (cm⁻¹)", "Centre − highest point (cm⁻¹)"), f"{r['argmax_diff']:+.2f}" if fin else "–",
                 ui(f"警告 > {qc['argmax_diff_max'] + 0.5 * meta['channel_cm1']:.1f}", f"warn > {qc['argmax_diff_max'] + 0.5 * meta['channel_cm1']:.1f}"), None),
            _row(ui("シフト (cm⁻¹)", "Shift (cm⁻¹)"), f"{r['shift']:+.3f}" if np.isfinite(r["shift"]) else "–", "", None),
            _row("R²", f"{r['r2']:.3f}" if np.isfinite(r["r2"]) else "–", "", None),
            _row(ui("残差の隣接相関 r₁（参考）", "Residual neighbour correlation r₁ (reference)"), f"{r['resid_r1']:+.2f}" if np.isfinite(r.get("resid_r1", np.nan)) else "–", "", None),
        ]
        st.dataframe(pd.DataFrame(table), hide_index=True, **WIDE_TABLE)
        spec_csv = pd.DataFrame({"raman_shift_cm1": binned.x, "intensity_counts": y})
        st.download_button(ui("この点のスペクトルを CSV で保存（Raman Maker で描ける）", "Save this spectrum as CSV (can be plotted in Raman Maker)"),
                           rc.to_csv_bytes(spec_csv), file_name=f"{os.path.splitext(name)[0]}_point{sel}_depth{r['depth_um']:.1f}um.csv", mime="text/csv")

# ============================================================================== tab 2: error indicators
with tab_qc:
    st.subheader(ui("1. 各点の合否", "1. Verdict of every point"))
    c1, c2 = st.columns([1, 1.3])
    counts = rc.reason_counts(judged)
    counts.insert(0, ui("理由", "Reason"), [reason_text("" if c == "ok" else c) for c in counts["reason"]])
    c1.dataframe(counts.drop(columns="reason").rename(columns={"n": ui("点数", "Points"), "percent": "%"}), hide_index=True, **WIDE_TABLE)
    c1.caption(ui("1 点に理由は 1 つ（S/N → 窓の端 → 半値幅 → 標準誤差の順に最初に当てはまったもの）。不合格の点は平均に入りません。",
                  "One reason per point (the first that applies: S/N → window edge → FWHM → standard error). Failed points are left out of the means."))
    by_line = prof[["depth_um", "n_total", "n_ok"]].copy()
    bar = go.Figure()
    bar.add_trace(go.Bar(x=by_line["depth_um"], y=by_line["n_ok"], name=ui("合格", "pass"), marker_color="#2E8B57"))
    bar.add_trace(go.Bar(x=by_line["depth_um"], y=by_line["n_total"] - by_line["n_ok"], name=ui("不合格", "failed"), marker_color=FAIL_GREY))
    bar.update_layout(barmode="stack", height=260, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", legend=dict(orientation="h", y=1.15),
                      xaxis_title=ui("表面からの深さ (µm)", "Depth from surface (µm)"), yaxis_title=ui("点数", "Points"))
    c2.plotly_chart(bar, key="bar_ok", config={"displayModeBar": False}, **WIDE_CHART)
    c2.caption(ui("不合格が特定の深さに偏っていると、その深さの平均は少ない点で決まります。", "If failures cluster at some depths, the means there rest on few points."))

    st.subheader(ui("2. 指標の分布", "2. Distribution of the indicators"))
    hc = st.columns(3)
    for col, (key, label, lims) in zip(hc, [("snr", "S/N", [qc["snr_min"]]), ("se", ui("中心の標準誤差 (cm⁻¹)", "Standard error of centre (cm⁻¹)"), [qc["se_max"]]),
                                            ("fwhm", ui("半値幅 (cm⁻¹)", "FWHM (cm⁻¹)"), [qc["fwhm_min"], qc["fwhm_max"]])]):
        v = judged[key].to_numpy(float)
        v = v[np.isfinite(v)]
        hi_clip = min(np.nanpercentile(v, 99), 4 * max(lims)) if len(v) else 1
        h = go.Figure(go.Histogram(x=np.clip(v, None, hi_clip), nbinsx=40, marker_color="#7A7A7A"))
        for lim in lims:
            h.add_vline(x=lim, line=dict(color=ORANGE, width=2))
        h.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", xaxis_title=label, yaxis_title=ui("点数", "Points"), bargap=0.05)
        col.plotly_chart(h, key=f"hist_{key}", config={"displayModeBar": False}, **WIDE_CHART)
    st.caption(ui("橙の線＝しきい値。分布の山がしきい値をまたいでいる場合、しきい値を少し動かすと合格点が大きく変わります。その場合は平均する点数を増やしてください。",
                  "Orange lines = limits. If the bulk of a distribution straddles a limit, a small change of the limit changes the number of passing points a lot; average more points in that case."))

    st.subheader(ui("3. 波数軸のドリフト（動かないはずのバンド）", "3. Drift of the wavenumber axis (a band that should not move)"))
    cj = cjudged[cjudged["ok"]]
    c1, c2 = st.columns([1.5, 1])
    dfig = go.Figure(go.Scatter(x=cj["acq"], y=cj["centre"], mode="markers", marker=dict(size=5, color=BLUE)))
    if np.isfinite(drift.get("change", np.nan)):
        xs_ = np.array([cjudged["acq"].min(), cjudged["acq"].max()])
        slope = drift["change"] / max(xs_[1] - xs_[0], 1e-9)
        mid = drift["mean"] - slope * (cj["acq"].mean() - xs_[0])
        dfig.add_trace(go.Scatter(x=xs_, y=mid + slope * (xs_ - xs_[0]), mode="lines", line=dict(color=ORANGE, width=2)))
    dfig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", showlegend=False,
                       xaxis_title=ui("測定の順番（スペクトル番号）", "Acquisition order (spectrum number)"), yaxis_title=ui(f"{check_name} の位置 (cm⁻¹)", f"Position of {check_name} (cm⁻¹)"))
    c1.plotly_chart(dfig, key="drift", config={"displayModeBar": False}, **WIDE_CHART)
    if np.isfinite(drift.get("change", np.nan)):
        c2.metric(ui("最初から最後までの変化", "Change from first to last spectrum"), f"{drift['change']:+.2f} cm⁻¹", f"± {drift['change_ci95']:.2f} (95% CI)", **NO_ARROW)
        c2.caption(ui(f"合格 {drift['n']} 点、ばらつき（SD）{drift['sd']:.2f} cm⁻¹。警告の目安は ±{warn_set['matrix_drift']:g} cm⁻¹。",
                      f"{drift['n']} passing points, scatter (SD) {drift['sd']:.2f} cm⁻¹. Warning level: ±{warn_set['matrix_drift']:g} cm⁻¹."))
        if drift["order_vs_depth"] > 0.9:
            c2.info(ui("このマップは深さの順に測られています。測定中のドリフトと、深さによる本当の変化は、このマップだけでは区別できません。区別するには、表面に平行な方向を先に走査するか、as-sintered 断面を同じ条件で測ります。",
                       "This map was measured in order of depth. Drift during the measurement and a real change with depth cannot be separated from this map alone. To separate them, scan parallel to the surface first, or map an as-sintered cross-section under the same conditions."))
    else:
        c2.info(ui("確認用バンドの合格点が少なく、判定できません。", "Too few passing points of the check band to judge."))

    st.subheader(ui("4. フィット条件を変えたときの差", "4. Sensitivity to the fit recipe"))
    st.caption(ui(f"合格点を、窓・関数・ベースラインを変えてフィットし直し、深さ 0–{win_to:g} µm の平均シフトを比べます。差が {warn_set['method_spread']:g} cm⁻¹ を超えると警告します。1 列平均のときは自動で実行します。",
                  f"Refits the passing points with a different window, profile and baseline and compares the mean shift at depth 0–{win_to:g} µm. A difference above {warn_set['method_spread']:g} cm⁻¹ raises a warning. With line averaging it runs automatically."))
    if st.button(ui("計算する", "Run"), key="run_method"):
        with st.spinner(ui("フィットし直しています…", "Refitting…")):
            st.session_state["_method"] = run_method_check(binned, judged, digest, method_key)
            st.session_state["_method_key"] = method_key
        st.rerun()
    if method is not None:
        show = method.copy()
        show.insert(0, ui("条件", "Recipe"), show["label_en" if EN else "label_ja"])
        st.dataframe(show[[ui("条件", "Recipe"), "shift", "diff_from_standard", "n_window", "n_ref", "n_failed"]].rename(columns={
            "shift": ui("平均シフト (cm⁻¹)", "Mean shift (cm⁻¹)"), "diff_from_standard": ui("標準との差 (cm⁻¹)", "Difference from standard (cm⁻¹)"),
            "n_window": ui("点数（表面側）", "Points (near surface)"), "n_ref": ui("点数（基準）", "Points (reference)"), "n_failed": ui("フィット不能", "Fits failed")}).round(3),
            hide_index=True, **WIDE_TABLE)

# ============================================================================== tab 3: depth profile
with tab_prof:
    c1, c2, c3 = st.columns(3)
    c1.number_input(ui("平均する深さの上限 (µm)", "Average from depth 0 to (µm)"), min_value=float(step_d), step=1.0, format="%.1f", key="win_to")
    p = prof[prof["n_ok"] > 0]
    pf = go.Figure()
    if info["ref_n"]:
        pf.add_vrect(x0=ref_from, x1=max(depth_max, ref_from) + step_d / 2, fillcolor="#000000", opacity=0.06, line_width=0)
    pf.add_hline(y=0, line=dict(color="#888888", width=1, dash="dash"))
    pf.add_trace(go.Scatter(x=p["depth_um"], y=p["shift"], mode="lines+markers", line=dict(color=BLUE, width=1.5), marker=dict(size=7, color=BLUE),
                            error_y=dict(type="data", array=p["shift_ci95"].fillna(0), color=BLUE, thickness=1, width=3),
                            customdata=np.c_[p["n_ok"], p["n_total"]], hovertemplate=ui("深さ %{x:.2f} µm<br>シフト %{y:+.2f} cm⁻¹<br>合格 %{customdata[0]} / %{customdata[1]} 点<extra></extra>",
                                                                                         "depth %{x:.2f} µm<br>shift %{y:+.2f} cm⁻¹<br>%{customdata[0]} of %{customdata[1]} points pass<extra></extra>")))
    pf.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", showlegend=False,
                     xaxis=dict(title=ui("表面からの深さ (µm)", "Depth from surface (µm)"), showline=True, linecolor="#888", zeroline=False),
                     yaxis=dict(title=ui("基準からのシフト (cm⁻¹)", "Shift from reference (cm⁻¹)"), showline=True, linecolor="#888", zeroline=False))
    st.plotly_chart(pf, key="profile", config={"displayModeBar": False}, **WIDE_CHART)
    basis = set(p["ci_basis"]) - {""}
    st.caption(ui("誤差棒は 95% 信頼区間。", "Error bars are 95% confidence intervals. ") + (
        ui("1 列を平均した 1 本のスペクトルなので、フィットの標準誤差（× 1.96）と基準のばらつきから求めています。", "Each line is one averaged spectrum, so they come from the standard error of the fit (× 1.96) and the scatter of the reference.")
        if basis == {"fit error"} else ui("同じ深さの点どうしのばらつきから求めています（Welch）。", "They come from the scatter between points of equal depth (Welch).")) + ui(
        " 灰色の帯＝基準領域。", " Grey band = reference region."))
    s1, s2, s3, s4 = st.columns(4)
    s1.metric(ui(f"0–{win_to:g} µm の平均シフト", f"Mean shift, 0–{win_to:g} µm"), f"{wm['shift']:+.2f} cm⁻¹" if wm["n"] else "–",
              f"± {wm['ci95']:.2f} (95% CI), SD {wm['sd']:.2f}, n = {wm['n']}" if wm["n"] > 1 else None, **NO_ARROW)
    s2.metric(ui("最大シフト", "Largest shift"), f"{summary.get('shift_max', np.nan):+.2f} cm⁻¹" if "shift_max" in summary else "–",
              ui(f"深さ {summary.get('shift_max_depth_um', np.nan):.1f} µm", f"at {summary.get('shift_max_depth_um', np.nan):.1f} µm") if "shift_max" in summary else None, **NO_ARROW)
    hd = summary.get("half_depth_um", np.nan)
    s3.metric(ui("半分になる深さ", "Depth of half the maximum"), f"{hd:.1f} µm" if np.isfinite(hd) else "–")
    lc = summary.get("line_ci95_typical", np.nan)
    s4.metric(ui("1 列の検出限界（基準領域の 95% CI）", "Detection limit of one line (95% CI in reference)"), f"± {lc:.2f} cm⁻¹" if np.isfinite(lc) else "–")
    st.caption(ui(f"「半分になる深さ」は、最大の列から内側へ進んで最初に最大の半分を下回る位置（直線補間）です。表面の位置の不確かさ（±{step_d:g} µm）がそのまま乗ります。",
                  f"The half depth is where the shift first falls below half its maximum going inward (linear interpolation). It carries the uncertainty of the surface position (±{step_d:g} µm)."))
    st.dataframe(prof.round(3), hide_index=True, height=260, **WIDE_TABLE)


# ============================================================================== tab 4: figure and export
FIG_LABEL_HELP = ui(
    "Raman Maker・XRD Maker と同じ書き方です。`cm^{-1}`（上付き）、`Yb_{2}Si_{2}O_{7}`（下付き）、`<i>…</i>`（斜体）、`<b>…</b>`（太字）。"
    "文字を選んで Ctrl+I / Ctrl+B / Ctrl+,（下付き）/ Ctrl+.（上付き）でも入ります（Mac は ⌘）。Enter で図に反映、空欄にするとその文字を出しません。"
    "図のフォントに日本語の字形はないので、英数字で書いてください。",
    "Same markup as Raman Maker / XRD Maker: `cm^{-1}` (superscript), `Yb_{2}Si_{2}O_{7}` (subscript), `<i>…</i>` (italic), `<b>…</b>` (bold). "
    "Or select text and press Ctrl+I / Ctrl+B / Ctrl+, (subscript) / Ctrl+. (superscript) (⌘ on a Mac). Press Enter to update; leave empty to omit the text. "
    "The figure fonts have no Japanese glyphs; use Latin text.")


def _fig_init():
    """Figure options live in st.session_state['fig_<name>']. A copy outside the widgets survives a change of file."""
    saved = st.session_state.get("_fig_saved")
    if saved is None:
        saved = dict(rf.FIG_DEFAULTS)
        if mode != "line":                                   # a 2-D map: next to the profile, two-column width
            saved.update(layout="side", width_mm=180.0, height_mm=70.0)
    for k, v in rf.figure_options(saved).items():
        st.session_state.setdefault(f"fig_{k}", v)


def _fig_apply(options: dict):
    for k, v in rf.figure_options(options).items():
        if k in options:
            st.session_state[f"fig_{k}"] = v


def _fig_quantity_changed():
    """The colour-bar label and the colour map follow the quantity, unless they were edited."""
    old, new = st.session_state.get("_fig_prev_q", "shift"), st.session_state["fig_quantity"]
    if st.session_state.get("fig_label_colorbar", "") in ("", rf.QUANTITY_LABELS[old]):
        st.session_state["fig_label_colorbar"] = rf.QUANTITY_LABELS[new]
    if st.session_state.get("fig_cmap") == rf.default_cmap(old):
        st.session_state["fig_cmap"] = rf.default_cmap(new)
    st.session_state["_fig_prev_q"] = new


with tab_out:
    st.subheader(ui("論文用の図", "Figure for the paper"))
    fig_file = st.file_uploader(ui("保存した図の設定を開く（JSON、任意）", "Open saved figure settings (JSON, optional)"), type=["json"], key="fig_upload",
                                help=ui("下の「図の設定 (JSON)」または「設定 (JSON)」で保存したファイル。ラベル・範囲・寸法などが戻ります（解析の設定は変わりません）。",
                                        "A file saved with 'Figure settings (JSON)' or 'Settings (JSON)' below. Restores labels, ranges, size etc. (the analysis settings stay as they are)."))
    _fig_init()
    if fig_file is not None:
        fig_sig = hashlib.sha1(fig_file.getvalue()).hexdigest()
        if st.session_state.get("_fig_loaded") != fig_sig:
            st.session_state["_fig_loaded"] = fig_sig
            try:
                loaded = json.loads(fig_file.getvalue().decode("utf-8-sig"))
                loaded = loaded.get("options", loaded.get("figure")) if isinstance(loaded, dict) else None
                if not isinstance(loaded, dict):
                    raise ValueError
                _fig_apply(loaded)
                st.session_state["_fig_prev_q"] = st.session_state["fig_quantity"]
            except (ValueError, UnicodeDecodeError):
                st.error(ui("図の設定として読めませんでした。", "This file does not contain figure settings."))
    st.session_state.setdefault("_fig_prev_q", st.session_state["fig_quantity"])

    c1, c2, c3, c4, c5, c6 = st.columns([1.3, 1.5, 1.2, 0.8, 0.8, 0.8])
    c1.selectbox(ui("内容", "Content"), rf.FIG_CHOICES["content"], key="fig_content",
                 format_func=lambda c: {"both": ui("マップ（帯）＋プロファイル", "map (strip) + profile"), "map": ui("マップ（帯）", "map (strip)"), "profile": ui("プロファイル", "profile")}[c])
    c2.selectbox(ui("並べ方", "Layout"), rf.FIG_CHOICES["layout"], key="fig_layout", disabled=st.session_state["fig_content"] != "both",
                 format_func=lambda c: {"stack": ui("縦（深さの軸を共有）", "stacked (shared depth axis)"), "side": ui("横並び", "side by side")}[c])
    c3.selectbox(ui("マップの量", "Map quantity"), rf.FIG_CHOICES["quantity"], key="fig_quantity", format_func=lambda q: QUANTITIES[q][0], on_change=_fig_quantity_changed)
    c4.number_input(ui("幅 (mm)", "Width (mm)"), *rf.FIG_BOUNDS["width_mm"], step=1.0, key="fig_width_mm")
    c5.number_input(ui("高さ (mm)", "Height (mm)"), *rf.FIG_BOUNDS["height_mm"], step=1.0, key="fig_height_mm")
    c6.number_input(ui("文字 (pt)", "Font (pt)"), *rf.FIG_BOUNDS["font_pt"], step=0.5, key="fig_font_pt")
    st.caption(ui("同じ深さの 1 列を平均したとき、マップは 1 本の帯になります。目安：1 段 88 mm、2 段 180 mm。",
                  "With line averaging the map is a single strip. Typical widths: 88 mm (one column), 180 mm (two columns)."))

    with st.expander(ui("ラベル（図の中の文字）", "Labels (text in the figure)"), expanded=True):
        l1, l2 = st.columns(2)
        l1.text_input(ui("深さの軸", "Depth axis"), key="fig_label_depth", help=FIG_LABEL_HELP)
        l2.text_input(ui("プロファイルの縦軸", "Profile y axis"), key="fig_label_profile", help=FIG_LABEL_HELP)
        l1.text_input(ui("カラーバー", "Colour bar"), key="fig_label_colorbar", help=FIG_LABEL_HELP)
        l2.text_input(ui("マップの縦軸（各点・点数指定のとき）", "Map y axis (2-D maps)"), key="fig_label_position", help=FIG_LABEL_HELP)
        l1.text_input(ui("パネル記号（マップ・帯）", "Panel letter (map / strip)"), key="fig_panel_map", help=ui("例：`b`。太字で左上に出ます。空欄なら出しません。", "e.g. `b`; drawn bold at the top left. Empty = none."))
        l2.text_input(ui("パネル記号（プロファイル）", "Panel letter (profile)"), key="fig_panel_profile", help=ui("例：`c`。太字で左上に出ます。空欄なら出しません。", "e.g. `c`; drawn bold at the top left. Empty = none."))
        st.caption(ui("例：`SiC TO shift (cm^{-1})`、`Δ<i>ω</i> (cm^{-1})`、`Depth from surface (µm)`。",
                      "e.g. `SiC TO shift (cm^{-1})`, `Δ<i>ω</i> (cm^{-1})`, `Depth from surface (µm)`."))

    with st.expander(ui("軸の範囲・目盛り・色", "Ranges, ticks and colours")):
        r1, r2, r3, r4 = st.columns(4)
        r1.checkbox(ui("深さの範囲を自動", "Automatic depth range"), key="fig_x_auto")
        r2.number_input(ui("深さ 最小 (µm)", "Depth min (µm)"), *rf.FIG_BOUNDS["x_min"], step=1.0, key="fig_x_min", disabled=st.session_state["fig_x_auto"])
        r3.number_input(ui("深さ 最大 (µm)", "Depth max (µm)"), *rf.FIG_BOUNDS["x_max"], step=1.0, key="fig_x_max", disabled=st.session_state["fig_x_auto"])
        r4.number_input(ui("深さの目盛り間隔（0＝自動）", "Depth tick step (0 = auto)"), *rf.FIG_BOUNDS["x_step"], step=1.0, key="fig_x_step")
        r1, r2, r3, r4 = st.columns(4)
        r1.checkbox(ui("シフトの範囲を自動", "Automatic shift range"), key="fig_y_auto")
        r2.number_input(ui("シフト 最小 (cm⁻¹)", "Shift min (cm⁻¹)"), *rf.FIG_BOUNDS["y_min"], step=0.5, key="fig_y_min", disabled=st.session_state["fig_y_auto"])
        r3.number_input(ui("シフト 最大 (cm⁻¹)", "Shift max (cm⁻¹)"), *rf.FIG_BOUNDS["y_max"], step=0.5, key="fig_y_max", disabled=st.session_state["fig_y_auto"])
        r4.number_input(ui("シフトの目盛り間隔（0＝自動）", "Shift tick step (0 = auto)"), *rf.FIG_BOUNDS["y_step"], step=0.5, key="fig_y_step")
        r1, r2, r3, r4 = st.columns(4)
        r1.checkbox(ui("色の範囲を自動", "Automatic colour range"), key="fig_c_auto",
                    help=ui("自動のとき、シフトは 0 を中心に対称（絶対値の 98 パーセンタイル、最小 ±0.5）、ほかの量は最小〜最大です。",
                            "Automatic: the shift is symmetric about 0 (98th percentile of the absolute value, at least ±0.5); other quantities run from min to max."))
        r2.number_input(ui("色 最小", "Colour min"), *rf.FIG_BOUNDS["c_min"], step=0.5, key="fig_c_min", disabled=st.session_state["fig_c_auto"])
        r3.number_input(ui("色 最大", "Colour max"), *rf.FIG_BOUNDS["c_max"], step=0.5, key="fig_c_max", disabled=st.session_state["fig_c_auto"])
        r4.selectbox(ui("カラーマップ", "Colour map"), rf.COLORMAPS, key="fig_cmap",
                     help=ui("シフトには 0 が白になる発散型（RdBu_r など）が向きます。", "For the shift, a diverging map with white at 0 (RdBu_r etc.) suits best."))

    with st.expander(ui("見た目と配置", "Appearance and layout")):
        a1, a2, a3, a4 = st.columns(4)
        a1.color_picker(ui("プロファイルの色", "Profile colour"), key="fig_color")
        a2.number_input(ui("マーカー (pt)", "Marker (pt)"), *rf.FIG_BOUNDS["marker_size"], step=0.5, key="fig_marker_size")
        a3.number_input(ui("線の太さ (pt)", "Line width (pt)"), *rf.FIG_BOUNDS["line_width"], step=0.1, key="fig_line_width")
        a4.number_input(ui("軸の太さ (pt)", "Axes width (pt)"), *rf.FIG_BOUNDS["axes_width"], step=0.1, key="fig_axes_width")
        a1, a2, a3, a4 = st.columns(4)
        a1.selectbox(ui("フォント", "Font"), rf.FIG_CHOICES["font_family"], key="fig_font_family")
        a2.number_input(ui("目盛りの長さ (pt)", "Tick length (pt)"), *rf.FIG_BOUNDS["tick_length"], step=0.5, key="fig_tick_length")
        a3.selectbox(ui("カラーバーの位置", "Colour bar"), rf.FIG_CHOICES["colorbar"], key="fig_colorbar",
                     format_func=lambda c: {"auto": ui("自動（縦並びは上、ほかは右）", "automatic (above when stacked, else right)"), "right": ui("右", "right"), "top": ui("上", "above")}[c])
        a4.number_input(ui("帯の高さ (mm)", "Strip height (mm)"), *rf.FIG_BOUNDS["strip_mm"], step=0.5, key="fig_strip_mm",
                        help=ui("縦並びで、1 列平均の帯を描くときの高さ。", "Height of the strip of line averages in the stacked layout."))
        b1, b2, b3, b4 = st.columns(4)
        b1.checkbox(ui("誤差棒（95% CI）", "Error bars (95% CI)"), key="fig_error_bars")
        b2.checkbox(ui("点を線でつなぐ", "Connect the points"), key="fig_connect")
        b3.checkbox(ui("各点の値も描く", "Individual points"), key="fig_points", disabled=mode == "line",
                    help=ui("1 列平均のときは、各列が 1 本のスペクトルなので描く点がありません。", "With line averaging each line is one spectrum, so there are no individual points."))
        b4.checkbox(ui("基準領域の帯", "Reference band"), key="fig_ref_band")
        b1, b2, b3, b4 = st.columns(4)
        b1.checkbox(ui("シフト 0 の破線", "Zero line"), key="fig_zero_line")
        b2.checkbox(ui("表面の破線（マップ）", "Surface line (map)"), key="fig_surface_line")
        b3.checkbox(ui("プロファイルを枠で囲む", "Box around the profile"), key="fig_box")
        b4.number_input(ui("横並びのマップの幅（割合）", "Map share of the width (side by side)"), *rf.FIG_BOUNDS["map_share"], step=0.05, key="fig_map_share")
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.checkbox(ui("余白を自動", "Automatic margins"), key="fig_margin_auto")
        for col_, (key_, ja_, en_) in zip((g2, g3, g4, g5), (("margin_left", "左 (mm)", "Left (mm)"), ("margin_right", "右 (mm)", "Right (mm)"),
                                                           ("margin_bottom", "下 (mm)", "Bottom (mm)"), ("margin_top", "上 (mm)", "Top (mm)"))):
            col_.number_input(ui(ja_, en_), *rf.FIG_BOUNDS[key_], step=0.5, key=f"fig_{key_}", disabled=st.session_state["fig_margin_auto"])

    fig_opts = rf.figure_options({k: st.session_state[f"fig_{k}"] for k in rf.FIG_DEFAULTS})
    st.session_state["_fig_saved"] = fig_opts
    fig_data = rf.figure_data(binned, judged, prof, info, axis, depth_all, ref_from, mode == "line")
    figp, fstyle, fig_notes = rf.draw(fig_data, fig_opts)
    content, width_mm = fig_opts["content"], fig_opts["width_mm"]
    for ja_, en_ in fig_notes:
        st.warning(en_ if EN else ja_)
    cut = rf.text_overflow(figp)
    if cut:
        sides = {"left": ui("左", "left"), "right": ui("右", "right"), "bottom": ui("下", "bottom"), "top": ui("上", "top")}
        st.warning(ui("文字が図の外にはみ出しています（", "Text reaches outside the figure (") + ", ".join(f"{sides[c.split()[0]]} {c.split(' ', 1)[1]}" for c in cut)
                   + ui("）。「余白を自動」を外して余白を増やすか、図を大きくしてください。", "). Untick 'Automatic margins' and widen the margin, or enlarge the figure."))
    png = export_figure(figp, "png", 300, fstyle)
    st.image(png, width=min(1000, int(width_mm * 5.2)))
    stem = os.path.splitext(name)[0]
    d1, d2, d3, d4, d5, _ = st.columns([1, 1.3, 1.3, 1, 1.6, 1.8])
    d1.download_button("PDF", export_figure(figp, "pdf", 300, fstyle), file_name=f"{stem}_{content}.pdf", mime="application/pdf", **WIDE_DOWNLOAD)
    d2.download_button("PNG (600 dpi)", export_figure(figp, "png", 600, fstyle), file_name=f"{stem}_{content}.png", mime="image/png", **WIDE_DOWNLOAD)
    d3.download_button("TIFF (600 dpi)", export_figure(figp, "tiff", 600, fstyle), file_name=f"{stem}_{content}.tiff", mime="image/tiff", **WIDE_DOWNLOAD)
    d4.download_button("SVG", export_figure(figp, "svg", 300, fstyle), file_name=f"{stem}_{content}.svg", mime="image/svg+xml", **WIDE_DOWNLOAD)
    d5.download_button(ui("図の設定 (JSON)", "Figure settings (JSON)"), rc.to_json_bytes({"format": rf.FIGURE_FORMAT, "app_version": APP_VERSION, "options": fig_opts}),
                       file_name=f"{stem}_figure.json", mime="application/json", **WIDE_DOWNLOAD)
    st.caption(ui(f"書き出しは指定した寸法（{width_mm:g} × {fig_opts['height_mm']:g} mm）のままで、切り詰めません。灰色＝不合格で値のない点、破線＝表面、灰色の帯＝基準領域。"
                  "図の説明文に、平均の単位・合格点数・誤差棒の意味を書いてください（下のレポートに記載があります）。",
                  f"Exports keep the size you set ({width_mm:g} × {fig_opts['height_mm']:g} mm); nothing is cropped. Grey = failed points without a value; dashed line = surface; grey band = reference region. "
                  "State the averaging unit, the number of passing points and the meaning of the error bars in the caption (see the report below)."))

    st.subheader(ui("データと記録", "Data and record"))
    run_time = datetime.now().astimezone().isoformat(timespec="seconds")
    settings = rc.settings_dict(app_version=APP_VERSION, file=name, sha1_16=digest, band=preset, window=[float(lo), float(hi)], spikes_removed=bool(repair),
                                fit="Lorentzian + linear baseline, least squares (SciPy curve_fit, trf), equal weights",
                                averaging=dict(mode=mode, columns_per_bin=bx, rows_per_bin=by), depth_axis=axis, surface_side="low" if direction == 1 else "high",
                                surface_um=surface, surface_guess_um=geom["surface_um"], reference_from_um=ref_from, qc=qc, check_band=check_name,
                                window_mean_to_um=win_to, map=meta, figure=fig_opts,
                                created=run_time, sha256=hashlib.sha256(data).hexdigest(), n_measured_spectra=int(rmap.n), n_fitted_spectra=int(len(judged)),
                                n_passing_spectra=int(judged["ok"].sum()), libraries=rc.library_versions(), fit_details=rc.FIT_DETAILS,
                                spike_detection={**rc.SPIKE_DEFAULTS, "channels_found": spike_info["n_channels"], "spectra_with_spike": spike_info["n_spectra"]},
                                qc_limits_start=qc_start, qc_limits_provisional=bool(limits_provisional), qc_limits_changed=bool(limits_changed),
                                warning_levels={**rc.WARN_DEFAULTS, **warn_set}, check_band_fwhm_limits=list(rc.CHECK_BAND_FWHM),
                                reference_default="0.6 x largest depth", fit_recipe_check="automatic (line averaging)" if mode == "line" else ("run by the user" if method is not None else "not run"),
                                random_numbers=("none used in the fit or in any reported number; residual check: numpy default_rng, "
                                                f"seed {rc.RESIDUAL_CHECK['seed']}, {rc.RESIDUAL_CHECK['n_sim']} simulated spectra"),
                                residual_check=resid, automatic_steps=[t for t in auto_steps],
                                qc_report=dict(overall=qc_overall, items=qc_items))
    lines = [f"Raman Map Maker {APP_VERSION} (core {rc.CORE_VERSION})  {run_time}", f"file: {name}  (sha1 {digest})",
             f"OVERALL QC GRADE: {qc_overall}" + ("" if qc_overall in (rq.PASS, rq.CAUTION) else "   <-- read the QC report below before using any number"),
             f"map: {meta['n_columns']} x {meta['n_rows']} points, step {meta['step_x_um']:g} x {meta['step_y_um']:g} um, {meta['scan_type']}, laser {meta['laser_nm']:.1f} nm, "
             f"{meta['channel_cm1']:.2f} cm-1 per channel, {meta['software']}",
             f"band: {preset}, window {lo:g}-{hi:g} cm-1; fit: Lorentzian + linear baseline (least squares, equal weights)",
             f"spikes: {int(spikes.sum())} channels in {int(spikes.any(axis=1).sum())} spectra found; {'removed by interpolation' if repair else 'not removed'}",
             f"averaging: {mode} ({bx or 'all'} columns x {by or 'all'} rows per fitted spectrum) -> {len(judged)} fitted spectra",
             f"depth axis: {axis.upper()}, surface at {axis.upper()} = {surface:.2f} um (automatic guess {geom['surface_um']:.2f}), uncertainty +/- {step_d:g} um",
             f"reference: depth >= {ref_from:g} um; mean {info['ref_mean']:.3f} cm-1, SD {info['ref_sd']:.3f}, n = {info['ref_n']}",
             "limits: " + ", ".join(f"{k} = {v:g}" for k, v in qc.items()), "", "verdicts:"]
    lines += [f"  {row.reason:10s} {row.n:5d}  ({row.percent:.1f}%)" for row in rc.reason_counts(judged).itertuples()]
    lines += ["", f"mean shift, depth 0-{win_to:g} um: {wm['shift']:+.3f} cm-1, 95% CI +/- {wm['ci95']:.3f}, SD {wm['sd']:.3f}, n = {wm['n']}",
              f"largest shift: {summary.get('shift_max', float('nan')):+.3f} cm-1 at {summary.get('shift_max_depth_um', float('nan')):.2f} um; half depth {summary.get('half_depth_um', float('nan')):.2f} um",
              f"check band {check_name}: change over the acquisition {drift.get('change', float('nan')):+.3f} +/- {drift.get('change_ci95', float('nan')):.3f} cm-1 "
              f"(n = {drift['n']}); |correlation| of acquisition order with depth = {drift['order_vs_depth']:.2f}"]
    if method is not None:
        lines += ["", "fit recipe check (mean shift near the surface):"] + [f"  {m_.method:14s} {m_.shift:+.3f}  (diff {m_.diff_from_standard:+.3f})" for m_ in method.itertuples()]
    else:
        lines += ["", "fit recipe check: not run"]
    lines += ["", "warnings:"] + ([f"  - {en}" for _, _, en in warnings] or ["  none"])
    lines += [""] + rq.report_lines(qc_items)
    lines += ["", "warning levels (provisional): " + ", ".join(f"{k} = {v:g}" for k, v in {**rc.WARN_DEFAULTS, **warn_set}.items()),
              f"width limits of this band: {'provisional (2 channels to half the window)' if limits_provisional else 'as validated for the SiC TO point measurements'}"
              + ("; limits changed by hand" if limits_changed else ""),
              f"check band width limits: {rc.CHECK_BAND_FWHM[0]:g}-{rc.CHECK_BAND_FWHM[1]:g} cm-1",
              "fit: " + "; ".join(f"{k}: {v}" for k, v in rc.FIT_DETAILS.items()),
              f"spike detection: threshold {rc.SPIKE_DEFAULTS['threshold']:g} x local noise, sharpness {rc.SPIKE_DEFAULTS['sharpness']:g}; {rc.SPIKE_DEFAULTS['repair']}",
              f"random numbers: none in the fit or in any reported number; residual check uses numpy default_rng, seed {rc.RESIDUAL_CHECK['seed']}, {rc.RESIDUAL_CHECK['n_sim']} simulated spectra",
              "libraries: " + ", ".join(f"{k} {v}" for k, v in rc.library_versions().items())]
    report = "\n".join(lines) + "\n"
    e1, e2, e3, e4 = st.columns(4)
    e1.download_button(ui("各点の結果 (CSV)", "Per-point results (CSV)"), rc.to_csv_bytes(judged.round(5)), file_name=f"{stem}_points.csv", mime="text/csv", **WIDE_DOWNLOAD)
    e2.download_button(ui("深さプロファイル (CSV)", "Depth profile (CSV)"), rc.to_csv_bytes(prof.round(5)), file_name=f"{stem}_profile.csv", mime="text/csv", **WIDE_DOWNLOAD)
    e3.download_button(ui("レポート (TXT)", "Report (TXT)"), report.encode("utf-8"), file_name=f"{stem}_report.txt", mime="text/plain", **WIDE_DOWNLOAD)
    e4.download_button(ui("設定 (JSON)", "Settings (JSON)"), rc.to_json_bytes(settings), file_name=f"{stem}_settings.json", mime="application/json", **WIDE_DOWNLOAD)
    st.caption(ui("各点の CSV には、不合格の点も理由つきですべて入っています（ok・reason・warn 列）。", "The per-point CSV contains every point, including the failed ones with their reason (columns ok, reason, warn)."))
    spike_csv = rc.spike_table(rmap, spikes, float(lo), float(hi), rc.repair_spikes(rmap.spectra, spikes) if repair else None)
    q1, q2, q3, _ = st.columns(4)
    q1.download_button(ui("QC レポート (CSV)", "QC report (CSV)"), rc.to_csv_bytes(rq.export_table(qc_items)), file_name=f"{stem}_qc.csv", mime="text/csv", **WIDE_DOWNLOAD)
    q2.download_button(ui("QC レポート (JSON)", "QC report (JSON)"),
                       rc.to_json_bytes({"format": "raman-map-maker-qc", "app_version": APP_VERSION, "created": run_time, "file": name, "sha256": settings["sha256"],
                                         "overall": qc_overall, "items": qc_items, "automatic_steps": auto_steps}),
                       file_name=f"{stem}_qc.json", mime="application/json", **WIDE_DOWNLOAD)
    q3.download_button(ui(f"スパイクの一覧 (CSV、{len(spike_csv)} 行)", f"Spike list (CSV, {len(spike_csv)} rows)"), rc.to_csv_bytes(spike_csv.round(5)),
                       file_name=f"{stem}_spikes.csv", mime="text/csv", **WIDE_DOWNLOAD)
    st.caption(ui(f"総合評価：{qc_overall}。" + ("" if qc_overall in (rq.PASS, rq.CAUTION) else "この状態の書き出しは診断用です。QC レポートを確認するまで、数値を結果として使わないでください。")
                  + "スパイクの一覧は、検出したチャンネルとその両隣について、測定値と解析に使った値を並べたものです。",
                  f"Overall grade: {qc_overall}. " + ("" if qc_overall in (rq.PASS, rq.CAUTION) else "Exports in this state are for diagnosis. Do not use the numbers as results until the QC report has been dealt with. ")
                  + "The spike list gives the measured value and the value used in the analysis for every flagged channel and its two neighbours."))
    st.code(report, language="text")

# ============================================================================== sidebar: PC version
st.sidebar.divider()
try:
    from build_bundle import create_bundle_bytes
    st.sidebar.download_button(ui("PC 版をダウンロード (ZIP)", "Download the PC version (ZIP)"), data=create_bundle_bytes(), file_name="Raman-Map-Maker-PC.zip",
                               mime="application/zip", **WIDE_DOWNLOAD)
    st.sidebar.caption(ui("展開して setup → launch の順に実行すると、この PC だけで動きます（README を参照）。",
                          "Unzip, run setup and then launch to use the app on this PC only (see the README)."))
except (ImportError, FileNotFoundError):
    pass

# ============================================================================== text shortcuts (same as Raman Maker / XRD Maker)
_SHORTCUTS_HTML = """<script>
(function () {
  const P = window.parent;
  if (!P || !P.document) return;
  const handler = function (e) {
    const el = e.target;
    if (!el || !(el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && (el.type === 'text' || !el.type)))) return;
    if (el.getAttribute('role') === 'combobox' || (el.closest && el.closest('[data-baseweb="select"]'))) return;
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key;
    let open = null, close = null;
    if (k === 'i' || k === 'I') { open = '<i>'; close = '</i>'; }
    else if (k === 'b' || k === 'B') { open = '<b>'; close = '</b>'; }
    else if (k === ',' || k === '=') { open = '_{'; close = '}'; }
    else if (k === '.' || k === '+') { open = '^{'; close = '}'; }
    if (!open) return;
    e.preventDefault();
    e.stopPropagation();
    const v = el.value || '';
    const a = (el.selectionStart == null) ? v.length : el.selectionStart;
    const b = (el.selectionEnd == null) ? a : el.selectionEnd;
    const nv = v.slice(0, a) + open + v.slice(a, b) + close + v.slice(b);
    const proto = el.tagName === 'TEXTAREA' ? P.HTMLTextAreaElement.prototype : P.HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, nv);
    el.dispatchEvent(new P.Event('input', { bubbles: true }));
    el.setSelectionRange(a + open.length, b + open.length);
  };
  if (P.__ramanMapMakerKeys) P.document.removeEventListener('keydown', P.__ramanMapMakerKeys, true);
  P.__ramanMapMakerKeys = handler;
  P.document.addEventListener('keydown', handler, true);
})();
</script>"""
if hasattr(st, "iframe"):
    st.iframe(_SHORTCUTS_HTML, height="content")
else:
    import streamlit.components.v1 as components
    components.html(_SHORTCUTS_HTML, height=0)
