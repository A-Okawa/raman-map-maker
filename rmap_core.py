"""Raman Map Maker - core: read a Renishaw WiRE map, fit one band at every pixel, judge every fit.

No Streamlit here, so the same functions run in tests and in scripts.

Fit model (same as raman_peakshift.py used for the point measurements):
    y = height / (1 + ((x - centre) / hwhm)^2) + b0 + b1 * (x - x_mid)
fitted by non-linear least squares (SciPy curve_fit, trf, bounded) with equal weights.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

CORE_VERSION = "0.5.0"

# ----------------------------------------------------------------------------------------- defaults
BAND_PRESETS = {
    "SiC TO (770-822)": (770.0, 822.0),
    "Yb2Si2O7 (905-940)": (905.0, 940.0),
    "Yb2Si2O7 (940-975)": (940.0, 975.0),
    "Si (500-540)": (500.0, 540.0),
}
QC_DEFAULTS = {
    "se_max": 0.6,          # cm-1, standard error of the fitted centre
    "snr_min": 5.0,         # fitted height / SD of the residual
    "fwhm_min": 7.0,        # cm-1
    "fwhm_max": 18.0,       # cm-1
    "edge_margin": 3.0,     # cm-1, centre must stay this far inside the window
    "argmax_diff_max": 1.5,  # cm-1 beyond half a channel: fitted centre vs highest point (warning only)
}
# Limits on the band width that were checked against measured data: only the SiC TO band (point measurements, 2026-10/11).
# For any other band the width limits are derived from the window and the channel width and are provisional.
VALIDATED_BANDS = ("SiC TO (770-822)",)
CHECK_BAND_FWHM = (3.0, 40.0)     # cm-1, width limits used for the drift-check band (other limits as for the main band)
SPIKE_DEFAULTS = {
    "threshold": 8.0,             # x local noise: height above the channels two steps away
    "sharpness": 0.85,            # that drop must exceed this part of the height above the local background
    "noise_window_channels": 41,
    "repair": "flagged channels and their two direct neighbours are replaced by linear interpolation from the nearest unflagged channels",
}
FIT_DETAILS = {
    "model": "y = height / (1 + ((x - centre) / hwhm)^2) + b0 + b1 * (x - x_mid)",
    "method": "non-linear least squares, scipy.optimize.curve_fit, method 'trf', equal weights, maxfev 4000",
    "start": "centre = highest point in the window; hwhm = 5 cm-1; height = highest point - median of the window ends; b0 = that median; b1 = 0",
    "bounds": "centre within the window; hwhm from 0.75 channel to the window width; height from 0 to 10 x (max - min) + start height; baseline free",
    "standard_error": "square root of the diagonal of the covariance scaled by the residual variance (absolute_sigma = False)",
}


def qc_defaults_for(band: str, lo: float, hi: float, channel: float) -> tuple[dict, bool]:
    """Pass/fail limits to start from for a band, and whether they are provisional.

    The validated band keeps QC_DEFAULTS. For any other band only the width limits differ:
    FWHM from 2 channels to half the window. These are not validated against data.
    """
    if band in VALIDATED_BANDS:
        return dict(QC_DEFAULTS), False
    q = dict(QC_DEFAULTS)
    q["fwhm_min"] = round(2.0 * float(channel), 2)
    q["fwhm_max"] = round(0.5 * (float(hi) - float(lo)), 2)
    return q, True


def library_versions() -> dict:
    import platform
    import scipy
    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}
    for name in ("matplotlib", "streamlit", "plotly"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = "not installed"
    try:
        from importlib.metadata import version
        out["renishawWiRE"] = version("renishawWiRE")
    except Exception:
        out["renishawWiRE"] = "unknown"
    return out


WARN_DEFAULTS = {
    "matrix_drift": 0.5,    # cm-1, change of the check band over the acquisition
    "method_spread": 0.3,   # cm-1, change of the shift when the fit recipe is varied
    "pass_rate_low": 0.5,   # fraction of pixels that pass
    "ref_n_fail": 2,        # passing spectra in the reference region: fewer -> no shift with an error
    "ref_n_warn": 10,       # fewer -> the shifts are not reliable
    "argmax_fraction": 0.05,  # part of the passing spectra whose centre is far from the highest point
    "drift_n_min": 10,      # passing spectra of the check band needed to judge drift
    "resid_p": 0.05,        # one-sided p below which the residuals count as structured (conventional 5 % level)
}
REASONS = ("no_fit", "low_snr", "se_large", "fwhm_out", "edge", "spike")
REASON_LABELS = {
    "no_fit": ("フィット不能", "fit failed"),
    "low_snr": ("S/N 不足", "low S/N"),
    "se_large": ("中心の誤差が大きい", "centre error too large"),
    "fwhm_out": ("半値幅が範囲外", "FWHM out of range"),
    "edge": ("中心が窓の端", "centre at window edge"),
    "spike": ("窓内にスパイク", "spike inside window"),
}


class MapReadError(ValueError):
    pass


@dataclass
class RamanMap:
    x: np.ndarray            # Raman shift, ascending (n_channels)
    spectra: np.ndarray      # (n_pixels, n_channels), acquisition order
    xpos: np.ndarray         # stage X per pixel (um)
    ypos: np.ndarray         # stage Y per pixel (um)
    col: np.ndarray          # column index per pixel (0 = smallest X)
    row: np.ndarray          # row index per pixel (0 = smallest Y)
    xs: np.ndarray           # unique X positions, ascending
    ys: np.ndarray           # unique Y positions, ascending
    step_x: float
    step_y: float
    meta: dict = field(default_factory=dict)
    acq: np.ndarray | None = None     # acquisition index per pixel (mean of the originals after binning)
    n_avg: np.ndarray | None = None   # number of measured spectra averaged into each pixel

    def __post_init__(self):
        if self.acq is None:
            self.acq = np.arange(len(self.xpos), dtype=float)
        if self.n_avg is None:
            self.n_avg = np.ones(len(self.xpos), dtype=int)

    @property
    def n(self) -> int:
        return len(self.xpos)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) = (n unique Y, n unique X)."""
        return len(self.ys), len(self.xs)

    def grid(self, values) -> np.ndarray:
        """Per-pixel values -> 2-D array [row, column]; missing pixels are NaN."""
        out = np.full(self.shape, np.nan)
        out[self.row, self.col] = np.asarray(values, float)
        return out

    def pixel_at(self, col: int, row: int) -> int | None:
        hit = np.flatnonzero((self.col == col) & (self.row == row))
        return int(hit[0]) if len(hit) else None


# ----------------------------------------------------------------------------------------- reading
def _unique_positions(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    v = np.asarray(values, float)
    span = float(v.max() - v.min())
    tol = max(span * 1e-6, 1e-6)
    order = np.argsort(v)
    groups = np.concatenate([[0], np.cumsum(np.diff(v[order]) > tol)])
    index = np.empty(len(v), int)
    index[order] = groups
    centres = np.array([v[index == g].mean() for g in range(groups[-1] + 1)])
    step = float(np.median(np.diff(centres))) if len(centres) > 1 else 0.0
    return centres, index, step


def read_wdf(data: bytes, filename: str = "map.wdf") -> RamanMap:
    """Read a WiRE .wdf map. Positions come from the file's own stage coordinates."""
    if data[:4] != b"WDF1":
        raise MapReadError("Renishaw WiRE の .wdf ファイルではありません（WDF1 ヘッダーがない）。 / Not a WiRE .wdf file.")
    try:
        from renishawWiRE import WDFReader
    except ImportError as exc:  # pragma: no cover
        raise MapReadError("renishawWiRE パッケージが必要です。 / The renishawWiRE package is required.") from exc
    with tempfile.NamedTemporaryFile(suffix=".wdf", delete=False) as handle:
        handle.write(data)
        path = handle.name
    try:
        try:
            reader = WDFReader(path)
        except Exception as exc:
            raise MapReadError(f".wdf を読めません / cannot read the .wdf file: {exc}") from exc
        try:
            x = np.asarray(reader.xdata, float)
            count = int(reader.count)
            spectra = np.asarray(reader.spectra, float).reshape(-1, len(x))[:count]
            xpos = np.asarray(getattr(reader, "xpos", np.zeros(count)), float)[:count]
            ypos = np.asarray(getattr(reader, "ypos", np.zeros(count)), float)[:count]
            meta = {
                "file": filename,
                "title": str(getattr(reader, "title", "")),
                "software": f"{getattr(reader, 'application_name', '')} "
                            + ".".join(str(v) for v in getattr(reader, "application_version", [])),
                "measurement_type": str(getattr(reader, "measurement_type", "")),
                "scan_type": str(getattr(reader, "scan_type", "")),
                "laser_nm": float(getattr(reader, "laser_length", np.nan)),
                "accumulations": int(getattr(reader, "accumulation_count", 0) or 0),
                "n_spectra": count,
                "n_planned": int(getattr(reader, "capacity", count) or count),
                "x_unit": str(getattr(reader, "xlist_unit", "")),
                "pos_unit": str(getattr(reader, "xpos_unit", "")),
            }
        finally:
            reader.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if count < 2 or spectra.shape[0] != count:
        raise MapReadError("マップではありません（スペクトルが 1 本）。 / This file is not a map.")
    order = np.argsort(x)
    x, spectra = x[order], spectra[:, order]
    xs, col, step_x = _unique_positions(xpos)
    ys, row, step_y = _unique_positions(ypos)
    if len(xs) * len(ys) < count:
        raise MapReadError("位置座標が格子になっていません。 / Stage positions do not form a grid.")
    meta.update(input_checks(x, spectra, col, row, xpos, ypos))
    meta.update(n_columns=len(xs), n_rows=len(ys), step_x_um=round(step_x, 4), step_y_um=round(step_y, 4),
                channel_cm1=round(float(np.median(np.diff(x))), 3), complete=bool(count == len(xs) * len(ys)),
                x_range=[round(float(x[0]), 1), round(float(x[-1]), 1)])
    return RamanMap(x=x, spectra=spectra, xpos=xpos, ypos=ypos, col=col, row=row, xs=xs, ys=ys,
                    step_x=step_x, step_y=step_y, meta=meta)


def input_checks(x, spectra, col, row, xpos, ypos, limit: int = 20) -> dict:
    """Facts about the input that the QC report judges. Nothing is changed or removed here."""
    bad = ~np.isfinite(np.asarray(spectra, float)).all(axis=1)
    cell = np.asarray(row, int) * (int(np.max(col)) + 1) + np.asarray(col, int)
    _, first, counts = np.unique(cell, return_index=True, return_counts=True)
    dup_cells = first[counts > 1]
    return {
        "n_nonfinite_spectra": int(bad.sum()),
        "nonfinite_spectra": [int(i) for i in np.flatnonzero(bad)[:limit]],
        "n_duplicate_positions": int((counts - 1).sum()),
        "duplicate_positions": [[round(float(xpos[i]), 3), round(float(ypos[i]), 3)] for i in dup_cells[:limit]],
        "x_finite_ascending": bool(np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)),
    }


# ----------------------------------------------------------------------------------------- binning
def bin_map(rmap: RamanMap, bx: int = 1, by: int = 1, spectra: np.ndarray | None = None,
            flags: np.ndarray | None = None) -> tuple[RamanMap, np.ndarray | None]:
    """Average bx columns x by rows of spectra into one pixel (0 = the whole axis).

    Averaging raises S/N by about sqrt(number of spectra). The band position of an averaged
    spectrum is the intensity-weighted mean over the averaged area. Incomplete bins at the far
    edge are kept (their n_avg is smaller). 'flags' (one bool per pixel) are OR-ed per bin.
    """
    y = rmap.spectra if spectra is None else spectra
    n_rows, n_cols = rmap.shape
    bx = n_cols if bx in (0, None) or bx > n_cols else int(bx)
    by = n_rows if by in (0, None) or by > n_rows else int(by)
    if bx == 1 and by == 1:
        out = RamanMap(x=rmap.x, spectra=np.asarray(y, float), xpos=rmap.xpos, ypos=rmap.ypos, col=rmap.col, row=rmap.row,
                       xs=rmap.xs, ys=rmap.ys, step_x=rmap.step_x, step_y=rmap.step_y, meta=dict(rmap.meta),
                       acq=rmap.acq, n_avg=rmap.n_avg)
        return out, (None if flags is None else np.asarray(flags, bool))
    gc, gr = rmap.col // bx, rmap.row // by
    key = gr * (gc.max() + 1) + gc
    keys = np.unique(key)
    spec, xp, yp, acq, navg, fl = [], [], [], [], [], []
    for k in keys:
        sel = key == k
        spec.append(y[sel].mean(axis=0)); xp.append(rmap.xpos[sel].mean()); yp.append(rmap.ypos[sel].mean())
        acq.append(rmap.acq[sel].mean()); navg.append(int(rmap.n_avg[sel].sum()))
        if flags is not None:
            fl.append(bool(np.asarray(flags, bool)[sel].any()))
    xp, yp = np.array(xp), np.array(yp)
    col = (keys % (gc.max() + 1)).astype(int)
    row = (keys // (gc.max() + 1)).astype(int)
    xs = np.array([xp[col == c].mean() for c in range(col.max() + 1)])
    ys = np.array([yp[row == r].mean() for r in range(row.max() + 1)])
    meta = dict(rmap.meta, bin_columns=bx, bin_rows=by, n_columns=len(xs), n_rows=len(ys))
    out = RamanMap(x=rmap.x, spectra=np.array(spec), xpos=xp, ypos=yp, col=col, row=row, xs=xs, ys=ys,
                   step_x=rmap.step_x * bx, step_y=rmap.step_y * by, meta=meta, acq=np.array(acq), n_avg=np.array(navg))
    return out, (None if flags is None else np.array(fl))


# ----------------------------------------------------------------------------------------- spikes
def find_spikes(spectra: np.ndarray, threshold: float = 8.0, sharpness: float = 0.85) -> np.ndarray:
    """Cosmic-ray spikes: features one or two channels wide.

    A channel is flagged when both hold:
    1. it stands above the channels two steps away on both sides by more than `threshold` x noise
       (noise = robust local spread of the second difference, 41 channels wide);
    2. that drop is more than `sharpness` of its height above the local background (channels 4-8
       steps away). A resolved Raman band, even a narrow one, loses far less than that over two
       channels, so the tops of real bands are not flagged.
    Returns a boolean mask [pixel, channel].
    """
    y = np.asarray(spectra, float)
    mask = np.zeros(y.shape, bool)
    n = y.shape[1]
    if n < 20:
        return mask
    # local noise: the noise grows with the background, which changes along a spectrum
    d2 = np.zeros_like(y)
    d2[:, 1:-1] = y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]
    noise = 1.4826 * median_filter(np.abs(d2), size=(1, 41), mode="nearest") / np.sqrt(6.0)
    overall = 1.4826 * np.median(np.abs(d2), axis=1, keepdims=True) / np.sqrt(6.0)
    noise = np.maximum(noise, 0.5 * overall)          # quiet stretches (spectrum ends) do not get a tiny noise level
    noise = np.where(noise > 0, noise, np.inf)[:, 8:n - 8]
    core = slice(8, n - 8)
    centre = y[:, core]
    two_away = np.maximum(y[:, 6:n - 10], y[:, 10:n - 6])
    ring = np.stack([y[:, 8 + k:n - 8 + k] for k in (-8, -7, -6, -5, -4, 4, 5, 6, 7, 8)], axis=0)
    background = np.median(ring, axis=0)
    drop = centre - two_away
    height = centre - background
    mask[:, core] = (drop > threshold * noise) & (drop > sharpness * height)
    return mask


def repair_spikes(spectra: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace flagged channels (and their immediate neighbours) by linear interpolation."""
    out = np.array(spectra, float, copy=True)
    wide = mask.copy()
    wide[:, 1:] |= mask[:, :-1]
    wide[:, :-1] |= mask[:, 1:]
    idx = np.arange(out.shape[1])
    for i in np.flatnonzero(wide.any(axis=1)):
        bad = wide[i]
        if bad.all():
            continue
        out[i, bad] = np.interp(idx[bad], idx[~bad], out[i, ~bad])
    return out


def spike_table(rmap: RamanMap, mask: np.ndarray, lo: float, hi: float, repaired: np.ndarray | None = None) -> pd.DataFrame:
    """One row per channel that spike removal touches: the flagged channels and their direct neighbours.

    'measured' is the value in the file; 'used' is the value the analysis used (equal to 'measured'
    when spikes are not removed, i.e. repaired is None).
    """
    wide = mask.copy()
    wide[:, 1:] |= mask[:, :-1]
    wide[:, :-1] |= mask[:, 1:]
    pix, ch = np.nonzero(wide)
    used = rmap.spectra if repaired is None else repaired
    return pd.DataFrame({
        "pixel": pix, "col": rmap.col[pix], "row": rmap.row[pix], "x_um": rmap.xpos[pix], "y_um": rmap.ypos[pix],
        "channel": ch, "raman_shift_cm1": rmap.x[ch], "flagged": mask[pix, ch], "in_fit_window": (rmap.x[ch] >= lo) & (rmap.x[ch] <= hi),
        "measured": rmap.spectra[pix, ch], "used": used[pix, ch], "replaced": repaired is not None,
    })


# ----------------------------------------------------------------------------------------- fitting
def _lorentz(x, c, w, h, b0, b1, xm):
    return h / (1.0 + ((x - c) / w) ** 2) + b0 + b1 * (x - xm)


def _gauss(x, c, w, h, b0, b1, xm):
    return h * np.exp(-np.log(2.0) * ((x - c) / w) ** 2) + b0 + b1 * (x - xm)


def _lorentz_quad(x, c, w, h, b0, b1, b2, xm):
    return h / (1.0 + ((x - c) / w) ** 2) + b0 + b1 * (x - xm) + b2 * (x - xm) ** 2


FIT_COLUMNS = ("centre", "se", "fwhm", "height", "base0", "base1", "resid_sd", "snr", "argmax", "argmax_diff", "r2", "resid_r1", "n_window")


def fit_one(x: np.ndarray, y: np.ndarray, lo: float, hi: float, profile: str = "lorentz", baseline: str = "linear") -> dict:
    """Fit one band in [lo, hi]. Returns NaNs (never raises) when the fit cannot be done."""
    out = {k: np.nan for k in FIT_COLUMNS}
    m = (x >= lo) & (x <= hi)
    xx, yy = x[m], np.asarray(y, float)[m]
    if len(xx) < 8 or not np.all(np.isfinite(yy)):
        return out
    xm = 0.5 * (lo + hi)
    edge = max(2, len(xx) // 8)
    base = float(np.median(np.r_[yy[:edge], yy[-edge:]]))
    k = int(np.argmax(yy))
    out["argmax"] = float(xx[k])
    h0 = max(float(yy[k] - base), 1e-9)
    span = float(yy.max() - yy.min()) or 1.0
    chan = float(np.median(np.diff(xx)))
    lo_b = [lo, chan * 0.75, 0.0, -np.inf, -np.inf]
    hi_b = [hi, (hi - lo), 10 * span + h0, np.inf, np.inf]
    p0 = [min(max(xx[k], lo + chan), hi - chan), 5.0, h0, base, 0.0]
    if baseline == "quadratic":
        f = lambda t, c, w, h, b0, b1, b2: _lorentz_quad(t, c, w, h, b0, b1, b2, xm)
        lo_b, hi_b, p0 = lo_b + [-np.inf], hi_b + [np.inf], p0 + [0.0]
    elif profile == "gauss":
        f = lambda t, c, w, h, b0, b1: _gauss(t, c, w, h, b0, b1, xm)
    else:
        f = lambda t, c, w, h, b0, b1: _lorentz(t, c, w, h, b0, b1, xm)
    p0[1] = min(max(p0[1], lo_b[1] * 1.01), hi_b[1] * 0.99)
    try:
        p, cov = curve_fit(f, xx, yy, p0=p0, bounds=(lo_b, hi_b), method="trf", maxfev=4000)
    except Exception:
        return out
    resid = yy - f(xx, *p)
    dof = max(len(xx) - len(p), 1)
    sd = float(np.sqrt(np.sum(resid ** 2) / dof))
    se = float(np.sqrt(cov[0, 0])) if np.all(np.isfinite(cov)) and cov[0, 0] >= 0 else np.nan
    ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    ss_res = float(np.sum(resid ** 2))
    out["resid_r1"] = float(np.sum(resid[1:] * resid[:-1]) / ss_res) if ss_res > 0 else np.nan      # diagnostic only; not used in the fit
    out["n_window"] = float(len(xx))
    out.update(centre=float(p[0]), se=se, fwhm=float(2 * p[1]), height=float(p[2]), base0=float(p[3]), base1=float(p[4]),
               resid_sd=sd, snr=float(p[2] / sd) if sd > 0 else np.nan,
               argmax_diff=float(p[0] - xx[k]), r2=float(1 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else np.nan)
    return out


RESIDUAL_CHECK = {"n_sim": 300, "seed": 20261202, "p_caution": 0.05, "quantile": 0.975}


def residual_check(x: np.ndarray, judged: pd.DataFrame, lo: float, hi: float, n_sim: int | None = None, seed: int | None = None) -> dict:
    """Do the residuals of the passing fits wave more than noise alone would make them?

    r1 = correlation of each residual with its neighbour. A band the model does not describe
    (a shoulder, a second band, a non-Lorentzian shape) leaves a wave in the residual and raises r1.
    Fitting five parameters pulls r1 below zero even for a perfect model, so r1 is not compared
    with zero but with simulated spectra: the fitted model of a typical passing spectrum (medians)
    plus white Gaussian noise of the residual SD, fitted in the same way (fixed seed).

    Map level: z = (mean r1 of the n passing spectra - simulated mean) / (simulated SD * sqrt(1/n + 1/n_sim)),
    one-sided p from the normal distribution. Spectrum level: r1 above the simulated 97.5 % point.
    Nothing is changed by this check.
    """
    n_sim = int(n_sim or RESIDUAL_CHECK["n_sim"])
    seed = int(RESIDUAL_CHECK["seed"] if seed is None else seed)
    out = dict(n=0, mean_r1=np.nan, null_mean=np.nan, null_sd=np.nan, null_q=np.nan, z=np.nan, p=np.nan, n_high=0, high=[],
               n_sim=n_sim, n_sim_ok=0, seed=seed, n_window=0)
    if "resid_r1" not in judged or not len(judged):
        return out
    ok = judged[judged["ok"] & np.isfinite(judged["resid_r1"])]
    out["n"] = int(len(ok))
    if not len(ok):
        return out
    med = ok[["centre", "fwhm", "height", "base0", "base1", "resid_sd"]].median()
    if not (np.all(np.isfinite(med)) and med["resid_sd"] > 0):
        return out
    xm = 0.5 * (lo + hi)
    x = np.asarray(x, float)
    model = _lorentz(x, med["centre"], med["fwhm"] / 2, med["height"], med["base0"], med["base1"], xm)
    rng = np.random.default_rng(seed)
    sim = np.array([fit_one(x, model + rng.normal(0.0, med["resid_sd"], len(x)), lo, hi)["resid_r1"] for _ in range(n_sim)])
    sim = sim[np.isfinite(sim)]
    out["n_sim_ok"] = int(len(sim))
    out["n_window"] = int(np.sum((x >= lo) & (x <= hi)))
    if len(sim) < max(30, n_sim // 2):
        return out
    null_mean, null_sd = float(sim.mean()), float(sim.std(ddof=1))
    q = float(np.quantile(sim, RESIDUAL_CHECK["quantile"]))
    mean_r1 = float(ok["resid_r1"].mean())
    # the simulated mean is itself uncertain (n_sim spectra), so both terms enter the standard error
    z = (mean_r1 - null_mean) / (null_sd * np.sqrt(1.0 / len(ok) + 1.0 / len(sim))) if null_sd > 0 else np.nan
    high = ok.index[ok["resid_r1"] > q]
    out.update(mean_r1=mean_r1, null_mean=null_mean, null_sd=null_sd, null_q=q, z=float(z), p=float(stats.norm.sf(z)) if np.isfinite(z) else np.nan,
               n_high=int(len(high)), high=[int(i) for i in high[:20]])
    return out


def fit_curve(x: np.ndarray, row: dict | pd.Series, lo: float, hi: float, n: int = 300):
    """Fitted curve and baseline of a Lorentz + linear fit, for plotting."""
    xm = 0.5 * (lo + hi)
    t = np.linspace(lo, hi, n)
    base = row["base0"] + row["base1"] * (t - xm)
    return t, _lorentz(t, row["centre"], row["fwhm"] / 2, row["height"], row["base0"], row["base1"], xm), base


def fit_map(rmap: RamanMap, lo: float, hi: float, spectra: np.ndarray | None = None, profile: str = "lorentz",
            baseline: str = "linear", progress=None) -> pd.DataFrame:
    """Fit every pixel. One row per pixel, in acquisition order."""
    y = rmap.spectra if spectra is None else spectra
    rows = []
    for i in range(rmap.n):
        rows.append(fit_one(rmap.x, y[i], lo, hi, profile, baseline))
        if progress is not None and (i % 50 == 0 or i == rmap.n - 1):
            progress((i + 1) / rmap.n)
    df = pd.DataFrame(rows, columns=list(FIT_COLUMNS))
    df.insert(0, "pixel", np.arange(rmap.n))
    df.insert(1, "col", rmap.col)
    df.insert(2, "row", rmap.row)
    df.insert(3, "x_um", rmap.xpos)
    df.insert(4, "y_um", rmap.ypos)
    df.insert(5, "acq", rmap.acq)
    df.insert(6, "n_avg", rmap.n_avg)
    return df


# ----------------------------------------------------------------------------------------- QC
def judge(fits: pd.DataFrame, lo: float, hi: float, qc: dict | None = None, spike_in_window: np.ndarray | None = None,
          channel: float = 1.0, spikes_repaired: bool = True) -> pd.DataFrame:
    """Add 'ok', 'reason' (first failed check) and 'warn' columns. Nothing is dropped.

    A spike inside the window fails the pixel when spikes were not repaired; when they were
    repaired the pixel is kept and carries the warning 'spike_repaired'.
    """
    q = {**QC_DEFAULTS, **(qc or {})}
    df = fits.copy()
    reason = np.full(len(df), "", dtype=object)

    def mark(mask, name):
        reason[(reason == "") & np.asarray(mask)] = name

    mark(~np.isfinite(df["centre"]) | ~np.isfinite(df["se"]), "no_fit")
    mark(~(df["snr"] >= q["snr_min"]), "low_snr")
    mark((df["centre"] < lo + q["edge_margin"]) | (df["centre"] > hi - q["edge_margin"]), "edge")
    mark((df["fwhm"] < q["fwhm_min"]) | (df["fwhm"] > q["fwhm_max"]), "fwhm_out")
    mark(~(df["se"] <= q["se_max"]), "se_large")
    spike = np.zeros(len(df), bool) if spike_in_window is None else np.asarray(spike_in_window, bool)
    if not spikes_repaired:
        mark(spike, "spike")
    df["reason"] = reason
    df["ok"] = reason == ""
    limit = q["argmax_diff_max"] + 0.5 * channel
    warn = np.where(df["ok"] & (df["argmax_diff"].abs() > limit), "argmax_diff", "")
    if spikes_repaired:
        warn = np.where(df["ok"] & spike, np.where(warn == "", "spike_repaired", warn + ";spike_repaired"), warn)
    df["warn"] = warn
    return df


def reason_counts(judged: pd.DataFrame) -> pd.DataFrame:
    n = len(judged)
    rows = [{"reason": "ok", "n": int(judged["ok"].sum())}]
    rows += [{"reason": r, "n": int((judged["reason"] == r).sum())} for r in REASONS]
    out = pd.DataFrame(rows)
    out["percent"] = (100 * out["n"] / max(n, 1)).round(1)
    return out[out["n"] > 0].reset_index(drop=True)


# ----------------------------------------------------------------------------------------- depth profile
def depth_of(rmap: RamanMap, axis: str, surface_um: float, direction: int) -> np.ndarray:
    """Depth of every pixel (um). axis 'x' or 'y'; direction +1: depth grows with the coordinate."""
    pos = rmap.xpos if axis == "x" else rmap.ypos
    return direction * (pos - surface_um)


def _mean_ci(values: np.ndarray) -> tuple[float, float, float, int]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    if n == 1:
        return float(v[0]), np.nan, np.nan, 1
    sd = float(v.std(ddof=1))
    return float(v.mean()), sd, float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)), n


def profile(rmap: RamanMap, judged: pd.DataFrame, axis: str, surface_um: float, direction: int,
            ref_from_um: float, ref_to_um: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Mean band position per line of equal depth, and the shift from the reference region.

    Reference = all passing pixels with ref_from <= depth (<= ref_to). The shift of a line is
    its mean minus the reference mean; its 95% CI combines both (Welch).
    """
    depth = depth_of(rmap, axis, surface_um, direction)
    line = rmap.col if axis == "x" else rmap.row
    ok = judged["ok"].to_numpy()
    centre = judged["centre"].to_numpy()
    fit_se = judged["se"].to_numpy()
    in_ref = ok & (depth >= ref_from_um - 1e-9) & ((depth <= ref_to_um + 1e-9) if ref_to_um is not None else True)
    ref_mean, ref_sd, ref_ci, ref_n = _mean_ci(centre[in_ref])
    ref_se = ref_sd / np.sqrt(ref_n) if ref_n > 1 else (float(fit_se[in_ref][0]) if ref_n == 1 else np.nan)
    if ref_n == 1:
        ref_ci = 1.96 * ref_se
    rows = []
    for g in np.unique(line):
        sel = line == g
        d = float(np.mean(depth[sel]))
        mean, sd, ci, n = _mean_ci(centre[sel & ok])
        shift = mean - ref_mean if n else np.nan
        if n > 1 and ref_n > 1:      # spread between pixels on both sides (Welch)
            va, vb = sd ** 2 / n, ref_sd ** 2 / ref_n
            se = np.sqrt(va + vb)
            nu = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (ref_n - 1)) if se > 0 else 1
            shift_ci = float(stats.t.ppf(0.975, nu) * se)
            basis = "pixel spread"
        elif n == 1 and np.isfinite(ref_se):   # one (averaged) spectrum on this line: its own fit error
            one = float(fit_se[sel & ok][0])
            ci = 1.96 * one
            shift_ci = float(1.96 * np.sqrt(one ** 2 + ref_se ** 2))
            basis = "fit error"
        else:
            shift_ci, basis = np.nan, ""
        rows.append(dict(line=int(g), depth_um=round(d, 3), n_total=int(sel.sum()), n_ok=n, centre_mean=mean, centre_sd=sd,
                         centre_ci95=ci, shift=shift, shift_ci95=shift_ci, ci_basis=basis,
                         in_reference=bool(np.any(in_ref & sel))))
    prof = pd.DataFrame(rows).sort_values("depth_um").reset_index(drop=True)
    info = dict(ref_mean=ref_mean, ref_sd=ref_sd, ref_ci95=ref_ci, ref_n=ref_n, ref_from_um=ref_from_um, ref_to_um=ref_to_um)
    return prof, info


def profile_summary(prof: pd.DataFrame, info: dict) -> dict:
    """Numbers one quotes: surface plateau, half depth, depth where the shift is gone."""
    out = dict(info)
    p = prof[(prof["depth_um"] >= -1e-9) & (prof["n_ok"] > 0)]
    if p.empty or not np.isfinite(info.get("ref_mean", np.nan)):
        return out
    peak = float(p["shift"].max())
    out["shift_max"] = peak
    out["shift_max_depth_um"] = float(p.loc[p["shift"].idxmax(), "depth_um"])
    # half depth: first crossing of half the maximum, going inward from the maximum (linear interpolation)
    after = p[p["depth_um"] >= out["shift_max_depth_um"]]
    half = peak / 2.0
    out["half_depth_um"] = np.nan
    d, s = after["depth_um"].to_numpy(), after["shift"].to_numpy()
    for i in range(1, len(d)):
        if s[i - 1] >= half > s[i]:
            out["half_depth_um"] = float(d[i - 1] + (s[i - 1] - half) / (s[i - 1] - s[i]) * (d[i] - d[i - 1]))
            break
    # detection limit of one line: 95% CI of a line mean in the reference region
    ref_lines = prof[prof["in_reference"] & np.isfinite(prof["shift_ci95"])]
    out["line_ci95_typical"] = float(ref_lines["shift_ci95"].median()) if len(ref_lines) else np.nan
    return out


def window_mean(rmap: RamanMap, judged: pd.DataFrame, axis: str, surface_um: float, direction: int,
                d_from: float, d_to: float, ref_mean: float) -> dict:
    """Mean shift of all passing pixels between two depths (pixel statistics)."""
    depth = depth_of(rmap, axis, surface_um, direction)
    sel = judged["ok"].to_numpy() & (depth >= d_from - 1e-9) & (depth <= d_to + 1e-9)
    mean, sd, ci, n = _mean_ci(judged["centre"].to_numpy()[sel] - ref_mean)
    return dict(d_from=d_from, d_to=d_to, shift=mean, sd=sd, ci95=ci, n=n)


# ----------------------------------------------------------------------------------------- map-level checks
def order_vs_depth(rmap: RamanMap, axis: str) -> float:
    """|correlation| between acquisition order and position along the depth axis (1 = measured line by line in depth)."""
    pos = rmap.xpos if axis == "x" else rmap.ypos
    if np.ptp(pos) == 0 or np.ptp(rmap.acq) == 0:
        return 0.0
    return float(abs(np.corrcoef(rmap.acq, pos)[0, 1]))


def drift_check(judged_check: pd.DataFrame) -> dict:
    """Change of a band that should not move (matrix band), over the acquisition order.

    Returned 'change' = slope x number of spectra: how far the axis moved from first to last spectrum.
    """
    d = judged_check[judged_check["ok"]]
    out = dict(n=len(d), change=np.nan, change_ci95=np.nan, p=np.nan, sd=np.nan)
    if len(d) < WARN_DEFAULTS["drift_n_min"]:
        return out
    r = stats.linregress(d["acq"].to_numpy(float), d["centre"].to_numpy(float))
    span = float(judged_check["acq"].max() - judged_check["acq"].min())
    out.update(change=float(r.slope * span), change_ci95=float(stats.t.ppf(0.975, len(d) - 2) * r.stderr * span),
               p=float(r.pvalue), sd=float(d["centre"].std(ddof=1)), mean=float(d["centre"].mean()))
    return out


METHOD_VARIANTS = (
    ("window_narrow", "窓を両側 3 cm⁻¹ 狭く", "window 3 cm⁻¹ narrower on both sides", dict(dlo=3.0, dhi=-3.0)),
    ("window_wide", "窓を両側 3 cm⁻¹ 広く", "window 3 cm⁻¹ wider on both sides", dict(dlo=-3.0, dhi=3.0)),
    ("gauss", "ガウス関数", "Gaussian profile", dict(profile="gauss")),
    ("quadratic", "2 次ベースライン", "quadratic baseline", dict(baseline="quadratic")),
)


def method_check(rmap: RamanMap, judged: pd.DataFrame, lo: float, hi: float, spectra: np.ndarray, axis: str,
                 surface_um: float, direction: int, ref_from_um: float, ref_to_um: float | None,
                 d_from: float, d_to: float, progress=None) -> pd.DataFrame:
    """Refit the passing pixels with other recipes; compare the mean shift in [d_from, d_to].

    The same pixels are used for every recipe, so the differences come from the recipe only.
    """
    depth = depth_of(rmap, axis, surface_um, direction)
    ok = judged["ok"].to_numpy()
    in_ref = ok & (depth >= ref_from_um - 1e-9) & ((depth <= ref_to_um + 1e-9) if ref_to_um is not None else True)
    in_win = ok & (depth >= d_from - 1e-9) & (depth <= d_to + 1e-9)
    need = np.flatnonzero(in_ref | in_win)
    base_c = judged["centre"].to_numpy()
    rows = [dict(method="standard", label_ja="標準（Lorentz＋直線）", label_en="standard (Lorentzian + linear)",
                 shift=float(base_c[in_win].mean() - base_c[in_ref].mean()), n_window=int(in_win.sum()), n_ref=int(in_ref.sum()),
                 n_failed=0)]
    total = len(METHOD_VARIANTS) * len(need)
    done = 0
    for name, ja, en, kw in METHOD_VARIANTS:
        c = np.full(rmap.n, np.nan)
        for i in need:
            r = fit_one(rmap.x, spectra[i], lo + kw.get("dlo", 0.0), hi + kw.get("dhi", 0.0),
                        kw.get("profile", "lorentz"), kw.get("baseline", "linear"))
            c[i] = r["centre"]
            done += 1
            if progress is not None and done % 100 == 0:
                progress(done / total)
        a, b = c[in_win], c[in_ref]
        rows.append(dict(method=name, label_ja=ja, label_en=en, shift=float(np.nanmean(a) - np.nanmean(b)),
                         n_window=int(np.isfinite(a).sum()), n_ref=int(np.isfinite(b).sum()),
                         n_failed=int((~np.isfinite(a)).sum() + (~np.isfinite(b)).sum())))
    out = pd.DataFrame(rows)
    out["diff_from_standard"] = out["shift"] - out.loc[0, "shift"]
    if progress is not None:
        progress(1.0)
    return out


def build_warnings(judged: pd.DataFrame, drift: dict | None, method: pd.DataFrame | None, info: dict | None,
                   meta: dict, warn: dict | None = None) -> list[tuple[str, str, str]]:
    """Map-level warnings as (level, Japanese, English). level: 'error' | 'warning'."""
    w = {**WARN_DEFAULTS, **(warn or {})}
    out = []
    rate = float(judged["ok"].mean()) if len(judged) else 0.0
    if not meta.get("complete", True):
        out.append(("warning", f"マップが途中で止まっています（{meta.get('n_spectra')} / {meta.get('n_planned')} 本）。",
                    f"The map is incomplete ({meta.get('n_spectra')} of {meta.get('n_planned')} spectra)."))
    if rate < w["pass_rate_low"]:
        out.append(("warning", f"合格したのは {rate:.0%} の点だけです。バンドのない点が多いか、窓・しきい値が合っていません。",
                    f"Only {rate:.0%} of the pixels pass. Many pixels have no band, or the window/limits do not suit the data."))
    n_arg = int(judged["warn"].astype(str).str.contains("argmax_diff").sum())
    if n_arg > w["argmax_fraction"] * max(int(judged["ok"].sum()), 1):
        out.append(("warning", f"合格点のうち {n_arg} 点で、フィットの中心と最大強度の位置が離れています。肩や 2 本目のピークを確認してください。",
                    f"In {n_arg} passing pixels the fitted centre is far from the highest point. Check for a shoulder or a second peak."))
    if drift and np.isfinite(drift.get("change", np.nan)) and abs(drift["change"]) >= w["matrix_drift"]:
        if drift.get("order_vs_depth", 0.0) > 0.9:
            out.append(("warning", f"確認用バンドが測定の最初から最後までに {drift['change']:+.2f} cm⁻¹ 動いています。このマップは深さの順に測られているので、"
                                   "波数ドリフトと、深さによる本当の変化を区別できません。",
                        f"The check band moved by {drift['change']:+.2f} cm⁻¹ from the first to the last spectrum. This map was measured in order of depth, "
                        "so wavenumber drift cannot be told apart from a real change with depth."))
        else:
            out.append(("warning", f"確認用バンドが測定の最初から最後までに {drift['change']:+.2f} cm⁻¹ 動いています（波数ドリフトの疑い）。",
                        f"The check band moved by {drift['change']:+.2f} cm⁻¹ from the first to the last spectrum (possible wavenumber drift)."))
    if method is not None and len(method) > 1:
        worst = float(method["diff_from_standard"].abs().max())
        if worst > w["method_spread"]:
            out.append(("warning", f"フィット条件を変えるとシフトが最大 {worst:.2f} cm⁻¹ 変わります。",
                        f"The shift changes by up to {worst:.2f} cm⁻¹ when the fit recipe is varied."))
    if info is not None:
        if info.get("ref_n", 0) < w["ref_n_fail"]:
            out.append(("error", f"基準領域の合格点が {info.get('ref_n', 0)} 点です。基準のばらつきがわからないので、シフトとその誤差を求められません。",
                        f"{info.get('ref_n', 0)} passing pixels in the reference region. Its spread is unknown, so the shift and its error cannot be given."))
        elif info.get("ref_n", 0) < w["ref_n_warn"]:
            out.append(("warning", f"基準領域の合格点が {info.get('ref_n', 0)} 点しかありません。シフトは信頼できません。",
                        f"Only {info.get('ref_n', 0)} passing pixels in the reference region. The shifts are not reliable."))
    return out


# ----------------------------------------------------------------------------------------- export helpers
def settings_dict(**kw) -> dict:
    return {"format": "raman-map-maker-settings", "core_version": CORE_VERSION, **kw}


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


def to_json_bytes(obj) -> bytes:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return json.dumps(obj, ensure_ascii=False, indent=2, default=default).encode("utf-8")


# ----------------------------------------------------------------------------------------- first guess of the geometry
def guess_geometry(rmap: RamanMap, lo: float, hi: float, spectra: np.ndarray | None = None, qc: dict | None = None) -> dict:
    """A starting guess for the depth axis, the side of the surface and its position.

    Depth axis = the axis along which the line-averaged total signal changes more.
    Surface side = the end with the stronger total signal (mounting resin / edge fluorescence).
    Surface position = midway between the last line without the band and the first line with it.
    It is only a guess: the user confirms it on the map, and the value used is exported.
    """
    y = rmap.spectra if spectra is None else spectra
    total = rmap.grid(y.sum(axis=1))
    along_x, along_y = np.nanmean(total, axis=0), np.nanmean(total, axis=1)
    rng = lambda v: (np.nanmax(v) - np.nanmin(v)) / max(abs(np.nanmean(v)), 1e-12) if len(v) > 1 else 0.0
    axis = "x" if rng(along_x) >= rng(along_y) else "y"
    prof = along_x if axis == "x" else along_y
    pos = rmap.xs if axis == "x" else rmap.ys
    step = rmap.step_x if axis == "x" else rmap.step_y
    k = max(1, len(prof) // 4)
    direction = 1 if np.nanmean(prof[:k]) >= np.nanmean(prof[-k:]) else -1     # +1: surface at the low-coordinate end
    lines, _ = bin_map(rmap, 1 if axis == "x" else 0, 0 if axis == "x" else 1, y)
    judged = judge(fit_map(lines, lo, hi), lo, hi, qc, channel=float(np.median(np.diff(rmap.x))))
    ok = judged.sort_values("x_um" if axis == "x" else "y_um")["ok"].to_numpy()
    order = np.arange(len(pos)) if direction == 1 else np.arange(len(pos))[::-1]
    first = next((i for i in order if ok[i]), order[0])
    surface = float(pos[first] - direction * step / 2.0)
    depth_max = float(direction * ((pos[-1] if direction == 1 else pos[0]) - surface))
    return dict(axis=axis, direction=direction, surface_um=round(surface, 3), depth_max_um=round(depth_max, 2))
