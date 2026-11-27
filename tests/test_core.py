"""Checks of rmap_core on synthetic maps with known answers.  Run:  python tests/test_core.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rmap_core as rc


def synthetic(nx=12, ny=8, noise=1.0, seed=0, shift_near=3.0, decay=4.0, empty_cols=1):
    """Band at 797 cm-1 + shift_near * exp(-depth/decay); the first column(s) have no band (outside the sample)."""
    rng = np.random.default_rng(seed)
    x = np.arange(700.0, 1000.0, 1.8)
    xpos = np.repeat(np.arange(nx) * 1.3, ny)
    ypos = np.tile(np.arange(ny) * 1.3, nx)
    spec, truth = [], []
    for xp in xpos:
        col = int(round(xp / 1.3))
        depth = (col - empty_cols + 0.5) * 1.3
        c = 797.0 + shift_near * np.exp(-max(depth, 0) / decay)
        band = 0.0 if col < empty_cols else 30.0 / (1 + ((x - c) / 6.0) ** 2)
        matrix = 0.0 if col < empty_cols else 40.0 / (1 + ((x - 925.0) / 5.0) ** 2)
        spec.append(50 + 0.02 * (x - 800) + band + matrix + rng.normal(0, noise, len(x)))
        truth.append(c if col >= empty_cols else np.nan)
    xs, col, sx = rc._unique_positions(xpos)
    ys, row, sy = rc._unique_positions(ypos)
    m = rc.RamanMap(x=x, spectra=np.array(spec), xpos=xpos, ypos=ypos, col=col, row=row, xs=xs, ys=ys, step_x=sx, step_y=sy,
                    meta={"channel_cm1": 1.8, "complete": True, "n_spectra": len(xpos), "n_planned": len(xpos)})
    return m, np.array(truth)


def test_fit_recovers_centre():
    m, truth = synthetic(noise=1.0)
    j = rc.judge(rc.fit_map(m, 770, 822), 770, 822, channel=1.8)
    ok = j["ok"].to_numpy()
    assert ok[np.isfinite(truth)].mean() > 0.95, "pixels with a band should pass"
    assert not ok[~np.isfinite(truth)].any(), "pixels without a band must fail"
    err = j["centre"].to_numpy()[ok] - truth[ok]
    assert abs(err.mean()) < 0.05 and err.std() < 0.3, (err.mean(), err.std())
    z = err / j["se"].to_numpy()[ok]                       # the reported standard error must be honest
    assert 0.7 < z.std() < 1.3, z.std()


def test_noise_fails_and_binning_rescues():
    m, truth = synthetic(noise=8.0, seed=1)
    j = rc.judge(rc.fit_map(m, 770, 822), 770, 822, channel=1.8)
    assert j["ok"].mean() < 0.4
    b, _ = rc.bin_map(m, 1, 0)
    assert b.shape == (1, 12) and int(b.n_avg[0]) == 8
    jb = rc.judge(rc.fit_map(b, 770, 822), 770, 822, channel=1.8)
    assert jb["ok"].sum() >= 9
    assert set(j.loc[~j["ok"], "reason"]) <= set(rc.REASONS)


def test_profile_and_geometry():
    m, truth = synthetic(nx=30, noise=1.0, seed=2)
    g = rc.guess_geometry(m, 770, 822)
    assert g["axis"] in ("x", "y")
    j = rc.judge(rc.fit_map(m, 770, 822), 770, 822, channel=1.8)
    surface = 1.3 * 0.5                                    # between the empty column and the first sample column
    prof, info = rc.profile(m, j, "x", surface, 1, 20.0)
    assert abs(info["ref_mean"] - 797.0) < 0.1, info
    s = rc.profile_summary(prof, info)
    assert abs(s["shift_max"] - 3.0 * np.exp(-0.65 / 4.0)) < 0.3, s
    assert abs(s["half_depth_um"] - (0.65 + 4.0 * np.log(2))) < 1.0, s   # exponential: half at decay * ln 2 past the first line


def test_spikes():
    m, _ = synthetic(noise=1.0, seed=3)
    y = m.spectra.copy()
    k = int(np.argmin(abs(m.x - 800)))
    y[5, k] += 400
    mask = rc.find_spikes(y)
    assert mask[5, k] and mask.sum() <= 3, mask.sum()
    fixed = rc.repair_spikes(y, mask)
    assert abs(fixed[5, k] - m.spectra[5, k]) < 15
    assert rc.find_spikes(m.spectra).sum() == 0, "a real band must not be flagged"


def test_drift_detected():
    m, _ = synthetic(noise=1.0, seed=4)
    drift = np.linspace(0, 1.0, m.n)                       # the axis moves by 1 cm-1 over the acquisition
    y = np.array([np.interp(m.x - d, m.x, s) for s, d in zip(m.spectra, drift)])
    mm = rc.RamanMap(**{**m.__dict__, "spectra": y})
    j = rc.judge(rc.fit_map(mm, 905, 940), 905, 940, {"fwhm_min": 3, "fwhm_max": 40}, channel=1.8)
    d = rc.drift_check(j)
    assert abs(d["change"] - 1.0) < 0.25, d
    d["order_vs_depth"] = rc.order_vs_depth(mm, "x")
    assert d["order_vs_depth"] > 0.9
    w = rc.build_warnings(j, d, None, {"ref_n": 50}, mm.meta)
    assert any("drift" in en for _, _, en in w)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
