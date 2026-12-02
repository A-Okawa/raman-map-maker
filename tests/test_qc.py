"""Checks of the QC report on artificial data (normal and abnormal cases).  Run:  python tests/test_qc.py

Everything here is synthetic. No measured data are used.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import rmap_core as rc
import rmap_qc as rq
from test_core import synthetic

LO, HI = 770.0, 822.0
C_LO, C_HI = rc.BAND_PRESETS["Yb2Si2O7 (905-940)"]


def with_input_checks(m, unit="1/cm"):
    m.meta.update(rc.input_checks(m.x, m.spectra, m.col, m.row, m.xpos, m.ypos), x_unit=unit)
    return m


def analyse(m, bx=1, by=0, repair=True, run_method=True, band="SiC TO (770-822)", ref_from=12.0, qc=None, lo=LO, hi=HI, warn=None):
    """The same steps as the app, with the QC items at the end."""
    spikes = rc.find_spikes(m.spectra)
    clean = rc.repair_spikes(m.spectra, spikes) if repair else m.spectra
    flag = spikes[:, (m.x >= lo) & (m.x <= hi)].any(axis=1)
    b, bflag = rc.bin_map(m, bx, by, clean, flag)
    start, provisional = rc.qc_defaults_for(band, lo, hi, 1.8)
    q = {**start, **(qc or {})}
    j = rc.judge(rc.fit_map(b, lo, hi), lo, hi, q, spike_in_window=bflag, channel=1.8, spikes_repaired=repair)
    surface = 1.3 * 1.5
    prof, info = rc.profile(b, j, "x", surface, 1, ref_from)
    cb, _ = rc.bin_map(m, bx, by, clean)
    cj = rc.judge(rc.fit_map(cb, C_LO, C_HI), C_LO, C_HI, {**q, "fwhm_min": rc.CHECK_BAND_FWHM[0], "fwhm_max": rc.CHECK_BAND_FWHM[1]}, channel=1.8)
    drift = rc.drift_check(cj)
    drift["order_vs_depth"] = rc.order_vs_depth(b, "x")
    method = rc.method_check(b, j, lo, hi, b.spectra, "x", surface, 1, ref_from, None, 0.0, 6.0) if (run_method and j["ok"].any()) else None
    spike_info = dict(n_channels=int(spikes.sum()), n_spectra=int(spikes.any(axis=1).sum()), n_fitted_in_window=int(bflag.sum()),
                      n_passing_in_window=int((bflag & j["ok"].to_numpy()).sum()), repaired=repair)
    resid = rc.residual_check(b.x, j, lo, hi) if j["ok"].any() else None
    items = rq.build(b.meta, j, info, drift, method, spike_info, band, "Yb2Si2O7 (905-940)", provisional, bool(qc), warn, resid)
    return {i["key"]: i for i in items}, rq.overall(items), j, prof, info, items


def good_map(**kw):
    m, truth = synthetic(nx=24, ny=12, noise=2.0, seed=12, shift_near=3.5, decay=6.0, empty_cols=2, **kw)      # seed 3 is one of the ~5 % of clean maps the residual check flags by chance
    return with_input_checks(m), truth


def test_normal_data_passes_and_answer_is_recovered():
    m, truth = good_map()
    items, overall, j, prof, info, _ = analyse(m)
    assert overall == rq.PASS, {k: v["grade"] for k, v in items.items()}
    assert all(i["grade"] == rq.PASS for i in items.values())
    assert abs(info["ref_mean"] - 797.0) < 0.3                      # known answer: 797 far from the surface
    near = prof[(prof["depth_um"] > 0) & (prof["depth_um"] < 1.5)]["shift"].iloc[0]
    assert abs(near - 3.5 * np.exp(-0.65 / 6.0)) < 0.6, near          # known answer at the first line inside the sample


def test_unevaluated_required_check_is_never_a_pass():
    m, _ = good_map()
    items, overall, *_ = analyse(m, run_method=False)
    assert items["method"]["grade"] == rq.NOT_EVALUATED and overall == rq.NOT_EVALUATED
    m2, _ = synthetic(nx=24, ny=12, noise=2.0, seed=3, shift_near=3.5, decay=6.0, empty_cols=2)      # no unit, no input checks
    items, overall, *_ = analyse(m2)
    assert items["input_unit"]["grade"] == rq.NOT_EVALUATED and items["input_values"]["grade"] == rq.NOT_EVALUATED and overall == rq.NOT_EVALUATED


def test_wrong_unit_fails_and_is_not_offset_by_good_checks():
    m, _ = good_map()
    m.meta["x_unit"] = "nm"
    items, overall, *_ = analyse(m)
    assert items["input_unit"]["grade"] == rq.FAIL and overall == rq.FAIL
    assert sum(i["grade"] == rq.PASS for i in items.values()) >= 7       # everything else is fine, the overall grade is still FAIL


def test_noisy_data_warns():
    m, _ = synthetic(nx=24, ny=12, noise=8.0, seed=4, shift_near=3.5, decay=6.0, empty_cols=2)
    items, overall, j, *_ = analyse(with_input_checks(m), bx=1, by=1)
    assert j["ok"].mean() < 0.5 and items["pass_rate"]["grade"] == rq.WARNING and overall in (rq.WARNING, rq.FAIL)


def test_missing_values_are_reported_not_filled():
    m, _ = good_map()
    before = m.spectra.copy()
    m.spectra[5, 40] = np.nan
    m.spectra[77, 60] = np.inf
    with_input_checks(m)
    items, overall, j, *_ = analyse(m, bx=1, by=1)
    it = items["input_values"]
    assert it["grade"] == rq.WARNING and "5, 77" in " ".join(it["details"]) and overall in (rq.WARNING, rq.FAIL)
    assert j.loc[5, "reason"] == "no_fit" and not j.loc[5, "ok"] and np.isnan(j.loc[5, "centre"])      # no substitute value
    assert np.isnan(m.spectra[5, 40]) and np.array_equal(np.nan_to_num(m.spectra, posinf=0), np.nan_to_num(np.where(np.isfinite(m.spectra), before, m.spectra), posinf=0))


def test_spikes_are_listed_with_measured_and_used_values():
    m, _ = good_map()
    k = int(np.argmin(np.abs(m.x - 797.0)))
    pix = int(np.flatnonzero(m.col == 6)[3])
    m.spectra[pix, k] += 4000.0
    original = m.spectra.copy()
    spikes = rc.find_spikes(m.spectra)
    assert spikes[pix, k]
    repaired = rc.repair_spikes(m.spectra, spikes)
    assert np.array_equal(m.spectra, original)                              # the measured data are not overwritten
    t = rc.spike_table(m, spikes, LO, HI, repaired)
    row = t[(t["pixel"] == pix) & (t["channel"] == k)].iloc[0]
    assert row["flagged"] and row["in_fit_window"] and row["replaced"] and row["measured"] == original[pix, k] and row["used"] < row["measured"] - 3000
    assert len(t[t["pixel"] == pix]) == 3                                   # the channel and its two neighbours
    t0 = rc.spike_table(m, spikes, LO, HI, None)
    assert (t0["measured"] == t0["used"]).all() and not t0["replaced"].any()
    items, overall, *_ = analyse(with_input_checks(m), bx=1, by=1)
    assert items["spikes"]["grade"] == rq.CAUTION and overall == rq.CAUTION
    items, overall, j, *_ = analyse(m, bx=1, by=1, repair=False)
    assert not j.loc[pix, "ok"] and j.loc[pix, "reason"] in rc.REASONS and items["spikes"]["grade"] == rq.CAUTION      # failed, not repaired


def test_duplicated_positions_and_incomplete_map():
    m, _ = good_map()
    m.xpos[10], m.ypos[10], m.col[10], m.row[10] = m.xpos[11], m.ypos[11], m.col[11], m.row[11]
    with_input_checks(m)
    m.meta.update(complete=False, n_spectra=m.n, n_planned=m.n + 12)
    items, *_ = analyse(m, bx=1, by=1)
    it = items["input_values"]
    assert it["grade"] == rq.WARNING and "duplicated 1" in it["value"] and "incomplete" in it["reason_en"]


def test_too_few_points_and_no_band():
    x = np.arange(770.0, 822.0, 1.8)
    assert np.isnan(rc.fit_one(x, np.ones_like(x), 790, 800)["centre"])                     # fewer than 8 channels: no fit, no guess
    m, _ = synthetic(nx=24, ny=12, noise=2.0, seed=5, empty_cols=24)                     # no band anywhere
    items, overall, j, prof, info, _ = analyse(with_input_checks(m))
    assert not j["ok"].any() and items["pass_rate"]["grade"] == rq.FAIL and items["reference"]["grade"] == rq.FAIL and overall == rq.FAIL
    assert items["method"]["grade"] == rq.NOT_EVALUATED and items["drift"]["grade"] == rq.NOT_EVALUATED
    assert np.isnan(info["ref_mean"]) and prof["shift"].isna().all()                          # no made-up numbers


def test_reference_region_grades():
    m, _ = good_map()
    items, overall, *_ = analyse(m, ref_from=24.0)            # 4 lines left in the reference
    assert items["reference"]["grade"] == rq.WARNING and overall == rq.WARNING
    items, overall, *_ = analyse(m, ref_from=27.5)            # 1 line left
    assert items["reference"]["grade"] == rq.FAIL and overall == rq.FAIL
    items, *_ = analyse(m, ref_from=24.0, warn={"ref_n_warn": 3})   # the level is the user's to set
    assert items["reference"]["grade"] == rq.PASS


def test_drift_warns_and_is_not_corrected():
    m, _ = good_map()
    step = 1.2 / m.n
    for i in range(m.n):                                        # the axis creeps by 1.2 cm-1 over the acquisition
        m.spectra[i] = np.interp(m.x - step * i, m.x, m.spectra[i])
    items, overall, j, prof, info, _ = analyse(m)
    assert items["drift"]["grade"] == rq.WARNING and overall == rq.WARNING and "order of depth" in items["drift"]["reason_en"]
    assert "No correction" in items["drift"]["action_en"]


def test_fit_recipe_dependence_warns():
    m, _ = good_map()
    side = 10.0 / (1 + ((m.x - 786.0) / 4.0) ** 2)             # a weak second band near the surface only
    for i in range(m.n):
        if 2 <= m.col[i] <= 7:
            m.spectra[i] += side
    items, overall, *_ = analyse(m)
    assert items["method"]["grade"] == rq.WARNING and overall == rq.WARNING, items["method"]["value"]


def test_residual_check_finds_a_second_band_the_other_checks_miss():
    m, _ = good_map()
    items, overall, *_ = analyse(m)
    r = items["residual"]
    assert r["grade"] == rq.PASS and "seed 20261202" in r["details"][0], r
    side = 8.0 / (1 + ((m.x - 784.0) / 4.0) ** 2)             # a weak second band near the surface only
    for i in range(m.n):
        if 2 <= m.col[i] <= 7:
            m.spectra[i] += side
    items, overall, j, *_ = analyse(m)
    others = {k: v["grade"] for k, v in items.items() if k != "residual"}
    assert set(others.values()) == {rq.PASS}, others                      # every other check passes ...
    assert items["residual"]["grade"] == rq.CAUTION and overall == rq.CAUTION, items["residual"]["value"]      # ... this one does not
    assert "not changed" in items["residual"]["action_en"]


def test_residual_check_is_calibrated_and_repeatable():
    x = np.arange(740.0, 852.0, 1.86)
    rng = np.random.default_rng(21)

    def judged(n, second=0.0):
        rows = [rc.fit_one(x, 300 / (1 + ((x - 796) / 6) ** 2) + 300 * second / (1 + ((x - 789) / 5) ** 2) + 100 + rng.normal(0, 15, x.size), 770, 822) for _ in range(n)]
        return rc.judge(pd.DataFrame(rows), 770, 822, channel=1.86)

    clean = [rc.residual_check(x, judged(20), 770, 822, n_sim=150, seed=k)["p"] for k in range(60)]
    assert np.mean(np.array(clean) < 0.05) <= 0.15, np.mean(np.array(clean) < 0.05)       # close to the nominal 5 %, not the 14-22 % of a fixed limit
    hit = [rc.residual_check(x, judged(20, 0.3), 770, 822, n_sim=150, seed=k)["p"] for k in range(15)]
    assert np.mean(np.array(hit) < 0.05) >= 0.8, hit
    j = judged(20)
    a, b = rc.residual_check(x, j, 770, 822), rc.residual_check(x, j, 770, 822)
    assert a == b and a["seed"] == rc.RESIDUAL_CHECK["seed"] and a["n_sim_ok"] == rc.RESIDUAL_CHECK["n_sim"]      # same seed, same answer
    assert -0.3 < a["null_mean"] < -0.1                                    # fitting five parameters pulls r1 below zero
    none = rc.residual_check(x, j.assign(ok=False), 770, 822)
    assert none["n"] == 0 and np.isnan(none["p"])
    m, _ = good_map()
    *_, items = analyse(m, run_method=True)
    it = {i["key"]: i for i in rq.build(m.meta, j, {"ref_n": 0}, None, None, {}, "SiC TO (770-822)", "x", False, False)}
    assert it["residual"]["grade"] == rq.NOT_EVALUATED                      # not run -> not evaluated, never a pass


def test_numerically_awkward_spectra_do_not_crash_or_pass():
    x = np.arange(700.0, 1000.0, 1.8)
    for y in (np.zeros_like(x), np.full_like(x, 5.0), np.full_like(x, 1e300), -np.abs(np.sin(x)) * 1e-300, np.where(x > 800, 1e308, 0.0)):
        r = rc.fit_one(x, y, LO, HI)
        j = rc.judge(pd.DataFrame([r]), LO, HI, channel=1.8)
        assert not bool(j["ok"][0]), (y[:3], r)
    r = rc.fit_one(x, 100.0 / (1 + ((x - 821.5) / 6.0) ** 2) + 10, LO, HI)       # band at the edge of the window
    assert rc.judge(pd.DataFrame([r]), LO, HI, channel=1.8)["reason"][0] == "edge"


def test_width_limits_follow_the_band():
    q, provisional = rc.qc_defaults_for("SiC TO (770-822)", 770, 822, 1.86)
    assert q == rc.QC_DEFAULTS and not provisional
    q, provisional = rc.qc_defaults_for("Si (500-540)", 500, 540, 1.0)
    assert provisional and q["fwhm_min"] == 2.0 and q["fwhm_max"] == 20.0 and q["se_max"] == rc.QC_DEFAULTS["se_max"]
    x = np.arange(480.0, 560.0, 1.0)
    y = 1000 / (1 + ((x - 520.5) / 2.0) ** 2) + 50 + np.random.default_rng(0).normal(0, 5, x.size)
    r = pd.DataFrame([rc.fit_one(x, y, 500, 540)])
    assert not rc.judge(r, 500, 540, rc.QC_DEFAULTS, channel=1.0)["ok"][0]       # the SiC limits reject a correct fit of a narrow band
    assert rc.judge(r, 500, 540, q, channel=1.0)["ok"][0] and abs(r["centre"][0] - 520.5) < 0.1
    m, _ = good_map()
    items, overall, *_ = analyse(m, band="custom")
    assert items["limits"]["grade"] == rq.CAUTION and overall == rq.CAUTION


def test_overall_rule_and_exports():
    def it(grade, required=True):
        return dict(grade=grade, required=required)
    assert rq.overall([it(rq.PASS), it(rq.PASS)]) == rq.PASS
    assert rq.overall([it(rq.PASS), it(rq.CAUTION, False)]) == rq.CAUTION
    assert rq.overall([it(rq.PASS), it(rq.NOT_EVALUATED)]) == rq.NOT_EVALUATED
    assert rq.overall([it(rq.CAUTION), it(rq.NOT_EVALUATED)]) == rq.NOT_EVALUATED
    assert rq.overall([it(rq.PASS), it(rq.NOT_EVALUATED, False)]) == rq.PASS
    assert rq.overall([it(rq.WARNING), it(rq.NOT_EVALUATED)]) == rq.WARNING
    assert rq.overall([it(rq.PASS)] * 6 + [it(rq.FAIL, False)]) == rq.FAIL
    assert rq.overall([]) == rq.NOT_EVALUATED
    m, _ = good_map()
    *_, items = analyse(m)
    assert list(rq.table(items).columns)[2] == "判定" and list(rq.table(items, True).columns)[2] == "Grade"
    assert len(rq.export_table(items)) == len(items) and rq.report_lines(items)[0] == "QC report: overall PASS"
    assert rc.to_json_bytes({"items": items}).startswith(b"{")
    v = rc.library_versions()
    assert {"python", "numpy", "scipy", "pandas", "renishawWiRE"} <= set(v)


def test_same_input_gives_the_same_numbers():
    m, _ = good_map()
    a, b = analyse(m), analyse(m)
    pd.testing.assert_frame_equal(a[2], b[2])
    pd.testing.assert_frame_equal(a[3], b[3])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
