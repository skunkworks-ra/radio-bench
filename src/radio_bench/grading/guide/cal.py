"""Calibration measures (agent corrected data against the guide's, cell by cell after per-scan averaging):
amp_dev     worst parallel hand of |median(|agent/guide|) - 1| on targets
bp_shape    worst channel's median amplitude ratio off the all-channel median, targets
phase_rms   rms phase of agent/guide on targets, degrees
j0319_cross rms of agent - guide on the leakage calibrator's cross hands, Jy
Each scores 1 at 0 and 0 at its break value; died_at lists measures at 0.
kept        share of the guide's unflagged target data (parallel hands) the agent also kept, at most 1;
            extra data the guide flagged costs nothing.
Total = average of the four scores times kept, so flagging most of the data cannot score well."""

from __future__ import annotations

import numpy as np

from radio_bench.grading.guide.vis import align

MEASURES = ("amp_dev", "bp_shape", "phase_rms", "j0319_cross")


def measure(agent: dict, ref: dict, target_fields: list[int], leak_field: int) -> dict[str, float]:
    am, rm, keys = align(agent, ref)
    out: dict[str, float] = {}
    t = np.isin(keys[:, 1], target_fields)
    a, r = am[t][:, [0, 3], :], rm[t][:, [0, 3], :]
    ok = np.isfinite(a) & np.isfinite(r) & (np.abs(r) > 0)
    if ok.sum() == 0:
        return {k: float("nan") for k in MEASURES}
    z = np.where(ok, a / np.where(ok, r, 1), np.nan)
    out["amp_dev"] = float(
        max(abs(np.nanmedian(np.abs(z[:, p][ok[:, p]])) - 1) for p in (0, 1) if ok[:, p].any())
    )
    ch = np.array(
        [
            np.nanmedian(np.abs(z[:, :, c])) if ok[:, :, c].any() else np.nan
            for c in range(z.shape[2])
        ]
    )
    med = np.nanmedian(ch)
    out["bp_shape"] = float(np.nanmax(np.abs(ch / med - 1)))
    out["phase_rms"] = float(np.degrees(np.sqrt(np.nanmean(np.angle(z[ok]) ** 2))))
    j = keys[:, 1] == leak_field
    a, r = am[j][:, [1, 2], :], rm[j][:, [1, 2], :]
    okj = np.isfinite(a) & np.isfinite(r)
    out["j0319_cross"] = (
        float(np.sqrt(np.mean(np.abs(a[okj] - r[okj]) ** 2))) if okj.any() else float("nan")
    )
    return out


def kept_fraction(agent: dict, ref: dict, target_fields: list[int]) -> float:
    a = {tuple(k): i for i, k in enumerate(agent["keys"])}
    kept = total = 0
    for j, k in enumerate(ref["keys"]):
        if k[1] not in target_fields:
            continue
        rc = ref["count"][j][[0, 3]].astype(np.int64)
        total += int(rc.sum())
        i = a.get(tuple(k))
        if i is not None:
            kept += int(np.minimum(agent["count"][i][[0, 3]], rc).sum())
    return kept / total if total else float("nan")


def score(meas: dict[str, float], zero: dict[str, float], kept: float) -> dict:
    sc = {
        k: (
            0.0
            if not np.isfinite(meas[k])
            else max(0.0, 1.0 - meas[k] / zero[k])
            if zero[k] > 0
            else float(meas[k] == 0)
        )
        for k in MEASURES
    }
    k = min(1.0, kept) if np.isfinite(kept) else 0.0
    return {
        "measured": meas,
        "scores": sc,
        "kept": k,
        "calibration_score": k * sum(sc.values()) / len(sc),
        "died_at": [k for k in MEASURES if sc[k] == 0.0],
    }
