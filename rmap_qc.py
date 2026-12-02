"""Raman Map Maker - QC report: one graded line per check, and an overall grade (no Streamlit here).

Grades
    PASS           the check meets its criterion
    CAUTION        something to be aware of; the numbers can be used
    WARNING        check or re-analyse before the numbers are used
    FAIL           the analysis failed or the numbers must not be used
    NOT EVALUATED  the check could not be made, or was not run

Overall grade = the worst single grade. A good check never offsets a bad one. When a required
check is NOT EVALUATED the overall grade cannot be PASS or CAUTION: it is NOT EVALUATED.
A run that finishes without an error is not a PASS; the grade is about the result.

This module only reads the results. It changes no data, no fit and no number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import rmap_core as rc

PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED = "PASS", "CAUTION", "WARNING", "FAIL", "NOT EVALUATED"
GRADES = (PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED)
_RANK = {PASS: 0, CAUTION: 1, WARNING: 3, FAIL: 4}
RAMAN_SHIFT_UNITS = ("1/cm",)


def _item(key, name, required, grade, value, criterion, reason, action=("", ""), details=None) -> dict:
    return dict(key=key, name_ja=name[0], name_en=name[1], required=bool(required), grade=grade, value=str(value),
                criterion_ja=criterion[0], criterion_en=criterion[1], reason_ja=reason[0], reason_en=reason[1],
                action_ja=action[0], action_en=action[1], details=list(details or []))


def overall(items: list[dict]) -> str:
    graded = [i["grade"] for i in items if i["grade"] != NOT_EVALUATED]
    worst = max(graded, key=_RANK.get) if graded else NOT_EVALUATED
    if worst in (FAIL, WARNING):
        return worst
    if any(i["grade"] == NOT_EVALUATED and i["required"] for i in items):
        return NOT_EVALUATED
    return worst


def build(meta: dict, judged: pd.DataFrame, info: dict, drift: dict | None, method: pd.DataFrame | None,
          spike_info: dict, band: str, check_band: str, limits_provisional: bool, limits_changed: bool,
          warn: dict | None = None, resid: dict | None = None) -> list[dict]:
    """The QC items for one analysis.

    spike_info: dict(n_channels, n_spectra, n_fitted_in_window, n_passing_in_window, repaired)
    resid: result of rmap_core.residual_check, or None when it was not run
    """
    w = {**rc.WARN_DEFAULTS, **(warn or {})}
    items = []
    n_all, n_ok = len(judged), int(judged["ok"].sum()) if len(judged) else 0

    # ---------------------------------------------------------------- input
    unit = str(meta.get("x_unit", "") or "")
    if not unit:
        items.append(_item("input_unit", ("横軸の単位", "Unit of the spectral axis"), True, NOT_EVALUATED, "–",
                           ("ラマンシフト (1/cm)", "Raman shift (1/cm)"),
                           ("ファイルに単位の記録がありません。", "The file does not state the unit."),
                           ("測定ソフトで横軸がラマンシフトであることを確認してください。", "Confirm in the acquisition software that the axis is Raman shift.")))
    elif unit in RAMAN_SHIFT_UNITS:
        items.append(_item("input_unit", ("横軸の単位", "Unit of the spectral axis"), True, PASS, unit,
                           ("ラマンシフト (1/cm)", "Raman shift (1/cm)"), ("", "")))
    else:
        items.append(_item("input_unit", ("横軸の単位", "Unit of the spectral axis"), True, FAIL, unit,
                           ("ラマンシフト (1/cm)", "Raman shift (1/cm)"),
                           (f"横軸の単位が {unit} です。窓・半値幅・シフトは cm⁻¹ として扱われるので、数値は使えません。",
                            f"The axis unit is {unit}. Window, width and shift are treated as cm⁻¹, so the numbers cannot be used."),
                           ("ラマンシフトで保存し直したファイルを使ってください。", "Use a file saved with a Raman-shift axis.")))

    if "n_nonfinite_spectra" not in meta:
        items.append(_item("input_values", ("入力値（欠損・重複）", "Input values (missing, duplicated)"), True, NOT_EVALUATED, "–",
                           ("NaN・Inf なし、位置の重複なし、全点を測定済み", "no NaN/Inf, no duplicated position, map complete"),
                           ("入力の確認結果がありません。", "No input check is available.")))
    else:
        n_bad, n_dup = int(meta["n_nonfinite_spectra"]), int(meta["n_duplicate_positions"])
        complete = bool(meta.get("complete", True))
        problems_ja, problems_en, details = [], [], []
        if n_bad:
            problems_ja.append(f"NaN または Inf を含むスペクトルが {n_bad} 本（フィットされず「フィット不能」になります）")
            problems_en.append(f"{n_bad} spectra contain NaN or Inf (not fitted; they get 'fit failed')")
            details.append("non-finite spectra (measurement order, first 20): " + ", ".join(map(str, meta.get("nonfinite_spectra", []))))
        if n_dup:
            problems_ja.append(f"同じ位置のスペクトルが {n_dup} 本余分にあります（マップでは 1 本しか表示されません）")
            problems_en.append(f"{n_dup} extra spectra share a position with another one (the map shows only one of them)")
            details.append("duplicated positions (x, y in µm, first 20): " + "; ".join(f"({a}, {b})" for a, b in meta.get("duplicate_positions", [])))
        if not complete:
            problems_ja.append(f"マップが途中で止まっています（{meta.get('n_spectra')} / {meta.get('n_planned')} 本）")
            problems_en.append(f"the map is incomplete ({meta.get('n_spectra')} of {meta.get('n_planned')} spectra)")
        if not meta.get("x_finite_ascending", True):
            problems_ja.append("横軸に欠損または重複があります")
            problems_en.append("the spectral axis has missing or repeated values")
        grade = WARNING if problems_ja else PASS
        items.append(_item("input_values", ("入力値（欠損・重複）", "Input values (missing, duplicated)"), True, grade,
                           f"non-finite {n_bad}, duplicated {n_dup}, complete {'yes' if complete else 'no'}",
                           ("NaN・Inf なし、位置の重複なし、全点を測定済み", "no NaN/Inf, no duplicated position, map complete"),
                           ("。".join(problems_ja) + ("。" if problems_ja else ""), ". ".join(problems_en) + ("." if problems_en else "")),
                           (("該当する点を確認してください。データは変更していません。", "Check the listed points. No data were changed.") if problems_ja else ("", "")), details))

    # ---------------------------------------------------------------- fits
    rate = n_ok / n_all if n_all else 0.0
    reasons = rc.reason_counts(judged) if n_all else pd.DataFrame(columns=["reason", "n", "percent"])
    breakdown = ", ".join(f"{r.reason} {r.n}" for r in reasons.itertuples())
    crit = (f"合格率 ≥ {w['pass_rate_low']:.0%}（暫定）", f"pass rate ≥ {w['pass_rate_low']:.0%} (provisional)")
    if n_ok == 0:
        items.append(_item("pass_rate", ("フィットの合格率", "Pass rate of the fits"), True, FAIL, f"0 / {n_all}", crit,
                           ("合格したスペクトルがありません。結果はありません。", "No spectrum passes. There is no result."),
                           ("窓、平均の単位、しきい値がデータに合っているか確認してください。", "Check that the window, the averaging and the limits suit the data."), [breakdown]))
    elif rate < w["pass_rate_low"]:
        items.append(_item("pass_rate", ("フィットの合格率", "Pass rate of the fits"), True, WARNING, f"{n_ok} / {n_all} ({rate:.0%})", crit,
                           ("合格点が少なく、残った点はバンドの強い点に偏ります。", "Few spectra pass; those that remain are biased towards points with a strong band."),
                           ("平均する点数を増やすか、マップの見せ方を 1 列平均のプロファイルにしてください。", "Average more points, or show the line-averaged profile instead of the map."), [breakdown]))
    else:
        items.append(_item("pass_rate", ("フィットの合格率", "Pass rate of the fits"), True, PASS, f"{n_ok} / {n_all} ({rate:.0%})", crit, ("", ""), details=[breakdown]))

    ref_n = int(info.get("ref_n", 0) or 0)
    crit = (f"基準領域の合格点 ≥ {w['ref_n_warn']}（暫定）。{w['ref_n_fail']} 未満は誤差を出せない", f"passing spectra in the reference region ≥ {w['ref_n_warn']} (provisional); below {w['ref_n_fail']} no error can be given")
    ref_value = f"n = {ref_n}" + (f", mean {info['ref_mean']:.3f}, SD {info['ref_sd']:.3f} cm-1" if ref_n > 1 else "")
    if ref_n < w["ref_n_fail"]:
        items.append(_item("reference", ("基準領域", "Reference region"), True, FAIL, ref_value, crit,
                           ("基準のばらつきがわからないので、シフトとその誤差を求められません。", "The spread of the reference is unknown, so the shift and its error cannot be given."),
                           ("基準領域を広げるか、平均の単位を見直してください。", "Widen the reference region or change the averaging.")))
    elif ref_n < w["ref_n_warn"]:
        items.append(_item("reference", ("基準領域", "Reference region"), True, WARNING, ref_value, crit,
                           ("基準の平均が少数の点で決まっています。", "The reference mean rests on few spectra."),
                           ("基準領域を広げてください。", "Widen the reference region.")))
    else:
        items.append(_item("reference", ("基準領域", "Reference region"), True, PASS, ref_value, crit, ("", "")))

    # ---------------------------------------------------------------- drift
    crit = (f"確認用バンドの測定中の変化 < {w['matrix_drift']:g} cm⁻¹（暫定）", f"change of the check band over the acquisition < {w['matrix_drift']:g} cm⁻¹ (provisional)")
    name = ("波数ドリフト（確認用バンド）", "Wavenumber drift (check band)")
    change = (drift or {}).get("change", np.nan)
    if drift is None or not np.isfinite(change):
        items.append(_item("drift", name, True, NOT_EVALUATED, f"{check_band}: n = {(drift or {}).get('n', 0)}", crit,
                           (f"確認用バンドの合格点が {w['drift_n_min']} 点未満で、ドリフトを判定できません。", f"Fewer than {w['drift_n_min']} passing spectra of the check band; drift cannot be judged."),
                           ("試料にあるバンドを確認用に選ぶか、測定の前後に標準試料を測ってください。", "Choose a check band the sample has, or measure a standard before and after the map.")))
    else:
        value = f"{check_band}: {change:+.2f} ± {drift.get('change_ci95', np.nan):.2f} cm-1 (n = {drift.get('n', 0)})"
        ordered = float(drift.get("order_vs_depth", 0.0)) > 0.9
        if abs(change) >= w["matrix_drift"]:
            reason = (("このマップは深さの順に測られているので、波数ドリフトと深さによる本当の変化を区別できません。", "This map was measured in order of depth, so drift cannot be told apart from a real change with depth.")
                      if ordered else ("波数ドリフトの疑いがあります。", "Possible wavenumber drift."))
            items.append(_item("drift", name, True, WARNING, value, crit, reason,
                               ("表面に平行な方向を先に走査するか、同じ条件で as-sintered 断面を測って比べてください。補正はしていません。",
                                "Scan parallel to the surface first, or compare with an as-sintered section measured in the same way. No correction is applied.")))
        else:
            items.append(_item("drift", name, True, PASS, value, crit, ("", "")))

    # ---------------------------------------------------------------- fit recipe
    crit = (f"フィット条件を変えたときのシフトの差 ≤ {w['method_spread']:g} cm⁻¹（暫定）", f"change of the shift when the fit recipe is varied ≤ {w['method_spread']:g} cm⁻¹ (provisional)")
    name = ("フィット条件への依存", "Dependence on the fit recipe")
    if method is None or len(method) < 2:
        items.append(_item("method", name, True, NOT_EVALUATED, "–", crit,
                           ("フィット条件の確認を実行していません。", "The fit-recipe check has not been run."),
                           ("「エラーの指標」タブで「計算する」を押してください。", "Press 'Run' in the 'Error indicators' tab.")))
    else:
        diffs = method["diff_from_standard"].to_numpy(float)[1:]
        n_failed = int(method["n_failed"].sum())
        details = [f"{m.method}: {m.shift:+.3f} (diff {m.diff_from_standard:+.3f}, failed {m.n_failed})" for m in method.itertuples()]
        if not np.all(np.isfinite(diffs)):
            items.append(_item("method", name, True, NOT_EVALUATED, "–", crit,
                               ("一部の条件でシフトを計算できませんでした。", "The shift could not be computed for some recipes."), details=details))
        else:
            worst = float(np.max(np.abs(diffs)))
            value = f"max |diff| {worst:.2f} cm-1" + (f", {n_failed} refits failed" if n_failed else "")
            if worst > w["method_spread"]:
                items.append(_item("method", name, True, WARNING, value, crit,
                                   ("シフトが窓・関数・ベースラインの選び方で変わります。", "The shift depends on the choice of window, profile or baseline."),
                                   ("スペクトルを開いて、肩や 2 本目のピーク、傾いた背景がないか確認してください。", "Open the spectra and look for a shoulder, a second peak or a sloping background."), details))
            else:
                items.append(_item("method", name, True, PASS, value, crit, ("", ""), details=details))

    # ---------------------------------------------------------------- not required: things to be aware of
    n_arg = int(judged["warn"].astype(str).str.contains("argmax_diff").sum()) if n_all else 0
    crit = (f"中心と最大点が離れた合格点 ≤ {w['argmax_fraction']:.0%}（暫定）", f"passing spectra whose centre is far from the highest point ≤ {w['argmax_fraction']:.0%} (provisional)")
    name = ("中心と最大強度点の差", "Fitted centre vs highest point")
    if n_ok == 0:
        items.append(_item("argmax", name, False, NOT_EVALUATED, "–", crit, ("合格したスペクトルがありません。", "No spectrum passes.")))
    elif n_arg > w["argmax_fraction"] * n_ok:
        idx = judged.index[judged["warn"].astype(str).str.contains("argmax_diff")][:20]
        items.append(_item("argmax", name, False, CAUTION, f"{n_arg} / {n_ok}", crit,
                           ("肩や 2 本目のピークがあると、中心が最大点からずれます。", "A shoulder or a second peak moves the centre away from the highest point."),
                           ("該当する点のスペクトルを確認してください。", "Check the spectra of these points."), ["fitted spectra (first 20): " + ", ".join(map(str, idx))]))
    else:
        items.append(_item("argmax", name, False, PASS, f"{n_arg} / {n_ok}", crit, ("", "")))

    name = ("残差の構造（モデルとの合い方）", "Structure in the residuals (fit of the model)")
    crit = (f"合格点の残差の隣接相関 r₁ の平均が、雑音だけの模擬スペクトルと差がない（片側 p ≥ {w['resid_p']:g}）",
            f"mean neighbour correlation r₁ of the residuals of the passing spectra no higher than for simulated noise-only spectra (one-sided p ≥ {w['resid_p']:g})")
    if resid is None or not resid.get("n") or not np.isfinite(resid.get("p", np.nan)):
        why = (("残差の確認を実行していません。", "The residual check was not run.") if resid is None else
               ("合格したスペクトルがないか、模擬スペクトルのフィットができませんでした。", "No spectrum passes, or the simulated spectra could not be fitted."))
        items.append(_item("residual", name, False, NOT_EVALUATED, "–", crit, why))
    else:
        value = (f"mean r1 {resid['mean_r1']:+.3f} (n = {resid['n']}); simulated {resid['null_mean']:+.3f}, SD {resid['null_sd']:.3f}; "
                 f"z = {resid['z']:+.2f}, p = {resid['p']:.3g}")
        details = [f"simulation: {resid['n_sim_ok']} of {resid['n_sim']} noise-only spectra from the median passing fit, seed {resid['seed']}, {resid['n_window']} channels in the window",
                   f"single spectra above the simulated 97.5 % point (r1 > {resid['null_q']:+.3f}; about 2.5 % expected by chance): {resid['n_high']} of {resid['n']}"
                   + (" - fitted spectra (first 20): " + ", ".join(map(str, resid["high"])) if resid["high"] else "")]
        if resid["p"] < w["resid_p"]:
            items.append(_item("residual", name, False, CAUTION, value, crit,
                               ("残差が、雑音だけの場合より波打っています。バンドがモデル（Lorentz 関数 1 本＋直線）と合っていない可能性があります："
                                "肩や 2 本目のバンド、Lorentz 関数でない形状（装置による広がりなど）、または隣り合うチャンネルの雑音の相関。"
                                f"問題のないマップでも、約 {w['resid_p']:.0%} は偶然に該当します。",
                                "The residuals wave more than noise alone would make them. The band may not follow the model (one Lorentzian + line): "
                                "a shoulder or second band, a non-Lorentzian shape (e.g. instrument broadening), or noise correlated between neighbouring channels. "
                                f"A clean map is flagged by chance in about {w['resid_p']:.0%} of cases."),
                               ("スペクトルを開いて残差を見てください。ずれが中心に対して対称なら中心への影響は小さく、片側だけの肩なら中心がずれます。"
                                "表面付近と基準領域で残差の形が違う場合、シフトにバンド形状の変化が混ざっている可能性があります。モデルは変更していません。",
                                "Open the spectra and look at the residuals. A misfit symmetric about the centre hardly moves it; a shoulder on one side does. "
                                "If the residual looks different near the surface and in the reference region, a change of band shape may be mixed into the shift. The model is not changed."), details))
        else:
            items.append(_item("residual", name, False, PASS, value, crit, ("", ""), details=details))

    name = ("窓内のスパイク", "Spikes inside the fit window")
    crit = ("合格点の窓内に、補間したチャンネルがない", "no interpolated channel inside the window of a passing spectrum")
    n_fit, n_pass = int(spike_info.get("n_fitted_in_window", 0)), int(spike_info.get("n_passing_in_window", 0))
    found = f"found: {spike_info.get('n_channels', 0)} channels in {spike_info.get('n_spectra', 0)} spectra; "
    if spike_info.get("repaired", True):
        if n_pass:
            items.append(_item("spikes", name, False, CAUTION, found + f"{n_pass} passing fitted spectra with a repaired channel in the window", crit,
                               ("フィットした範囲のデータが補間で置き換えられています。", "Data inside the fitted range were replaced by interpolation."),
                               ("スパイクの一覧（CSV）と該当点のスペクトルを確認してください。", "Check the spike list (CSV) and the spectra of these points.")))
        else:
            items.append(_item("spikes", name, False, PASS, found + "none inside the window of a passing spectrum", crit, ("", "")))
    else:
        if n_fit:
            items.append(_item("spikes", name, False, CAUTION, found + f"{n_fit} fitted spectra failed for a spike in the window (not repaired)", crit,
                               ("スパイクを除いていないので、該当するスペクトルは不合格にしています。", "Spikes are not removed, so these spectra are failed."),
                               ("除外された点の数と位置を確認してください。", "Check how many points were excluded, and where.")))
        else:
            items.append(_item("spikes", name, False, PASS, found + "none inside the window (spikes not removed)", crit, ("", "")))

    name = ("合否のしきい値の根拠", "Basis of the pass/fail limits")
    crit = ("測定データで確かめたしきい値を使っている", "limits that were checked against measured data")
    changed = (" 一部を手で変更しています。", " Some were changed by hand.") if limits_changed else ("", "")
    if limits_provisional:
        items.append(_item("limits", name, False, CAUTION, band, crit,
                           ("このバンドの半値幅のしきい値は、窓とチャンネル幅から決めた暫定値です（下限 2 チャンネル、上限 窓幅の半分）。" + changed[0],
                            "For this band the width limits are provisional, derived from the window and the channel width (2 channels to half the window)." + changed[1]),
                           ("代表的なスペクトルで半値幅を確認し、しきい値を決めてください。", "Check the width on typical spectra and set the limits.")))
    elif limits_changed:
        items.append(_item("limits", name, False, CAUTION, band, crit,
                           ("しきい値を初期値から変更しています。", "The limits were changed from their defaults."),
                           ("変更した値と理由を記録してください（設定 JSON に値が入ります）。", "Record the values and the reason (the settings JSON holds the values).")))
    else:
        items.append(_item("limits", name, False, PASS, band, crit, ("", "")))
    return items


def table(items: list[dict], english: bool = False) -> pd.DataFrame:
    lang = "en" if english else "ja"
    cols = (("Check", "項目"), ("Required", "必須"), ("Grade", "判定"), ("Value", "値"), ("Criterion", "基準"), ("Reason", "理由"), ("What to check", "確認すること"))
    rows = [[i[f"name_{lang}"], ("yes" if english else "○") if i["required"] else "", i["grade"], i["value"], i[f"criterion_{lang}"],
             i[f"reason_{lang}"], i[f"action_{lang}"]] for i in items]
    return pd.DataFrame(rows, columns=[c[0] if english else c[1] for c in cols])


def export_table(items: list[dict]) -> pd.DataFrame:
    """The full QC table for CSV export (both languages, details joined)."""
    df = pd.DataFrame(items)
    df["details"] = df["details"].apply(lambda d: " | ".join(d))
    return df


def report_lines(items: list[dict]) -> list[str]:
    out = [f"QC report: overall {overall(items)}"]
    for i in items:
        out.append(f"  [{i['grade']:13s}] {i['name_en']}{' (required)' if i['required'] else ''}: {i['value']}")
        out.append(f"      criterion: {i['criterion_en']}")
        if i["reason_en"]:
            out.append(f"      reason: {i['reason_en']}")
        for d in i["details"]:
            out.append(f"      {d}")
    return out
