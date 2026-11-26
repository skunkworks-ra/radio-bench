"""Pure metric extractor for the `polcal` stage (zero dataset branches).

Reads the Kcross, D and Xf caltables found by `VisCal` keyword, the leakage, angle and phase
calibrators' `CORRECTED_DATA`, and the agent's IQUV image. Emits measurements only; no pass/fail
tolerances live here.

Conventions (CASA Measurement Equation, `P` applied inside `D`):
- circular: feed-frame `RL = (Q + iU) e^{-2i chi} + I (d_Ri + d_Lj*)`. With `parang=True` the
  corrected data are sky frame, so the feed frame is recovered as `RL_corr * e^{-2i chi}`.
- linear: feed-frame `XY = U_psi + iV + I d`, `U_psi = -Q sin(2 chi) + U cos(2 chi)`, recovered by
  rotating the corrected coherency matrix `C_f = R(chi) C_s R(chi)^T`.
`chi` is the parallactic angle plus the `FEED` receptor angle.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from radio_bench.grading.extractors.common import (
    DiscoveredCaltable,
    check_table_multiused,
    discover_caltables_by_viscal,
    iter_ddid_chunks,
    ms_has_field_with_column,
    open_ro_table,
    read_ddid_corr_types,
    read_ddid_to_spw_map,
    resolve_field_id_by_name,
    resolve_scratch_root,
)
from radio_bench.grading.schema import ExtractConfig, ObservableRecord, finite_observable

CIRCULAR_CORR_TYPES = frozenset({5, 6, 7, 8})
LINEAR_CORR_TYPES = frozenset({9, 10, 11, 12})

_OMEGA_SIDEREAL_RAD_S = 2.0 * math.pi / 86164.0905

POLCAL_OBSERVABLE_KEYS: tuple[tuple[str, str | None], ...] = (
    ("pol.kcross_ns", "ns"),
    ("pol.dterm_amp_median", None),
    ("pol.dterm_amp_p90", None),
    ("pol.residual_leakage_frac", None),
    ("pol.leakcal_pa_spread_deg", "deg"),
    ("pol.anglecal_evpa_deg", "deg"),
    ("pol.anglecal_fracpol", None),
    ("pol.phasecal_fracpol", None),
    ("pol.phasecal_evpa_deg", "deg"),
    ("pol.target_fracpol", None),
    ("pol.target_evpa_deg", "deg"),
    ("pol.target_v_over_i", None),
    ("pol.verifier_tclean_wall_sec", "s"),
)


def _latest_caltable(cts: list[DiscoveredCaltable], role: str) -> DiscoveredCaltable | None:
    cands = [c for c in cts if c.role == role]
    if not cands:
        return None

    def _mtime(c: DiscoveredCaltable) -> float:
        try:
            return float((c.path / "table.dat").stat().st_mtime)
        except OSError:
            return 0.0

    return max(cands, key=_mtime)


def _iter_caltable_spw(tb: Any, cols: tuple[str, ...]) -> Any:
    """Yield `(spw_id, {col: array})` per `SPECTRAL_WINDOW_ID` (per-SPW shapes may differ)."""
    spws = sorted(int(s) for s in np.unique(np.asarray(tb.getcol("SPECTRAL_WINDOW_ID"))))
    for spw in spws:
        sub = tb.query(f"SPECTRAL_WINDOW_ID == {spw}")
        try:
            if int(sub.nrows()) == 0:
                continue
            yield spw, {c: np.asarray(sub.getcol(c)) for c in cols}
        finally:
            with contextlib.suppress(Exception):
                sub.close()
            with contextlib.suppress(Exception):
                sub.done()


def measure_kcross_ns(ct_path: Path) -> dict[str, float]:
    """Median cross-hand delay `FPARAM[0] - FPARAM[1]` (ns) over unflagged rows, per SPW."""
    out: dict[str, float] = {}
    with open_ro_table(ct_path) as tb:
        for spw, cols in _iter_caltable_spw(tb, ("FPARAM", "FLAG")):
            fp = cols["FPARAM"].astype(np.float64)
            flg = cols["FLAG"].astype(bool)
            if fp.shape[0] >= 2:
                good = ~flg[0, 0, :] & ~flg[1, 0, :]
                dly = fp[0, 0, :] - fp[1, 0, :]
            else:
                good = ~flg[0, 0, :]
                dly = fp[0, 0, :]
            dly = dly[good & np.isfinite(dly)]
            if dly.size:
                out[str(spw)] = float(np.median(dly))
    return out


def measure_dterm_amps(ct_path: Path) -> tuple[float | None, float | None]:
    """Median and 90th percentile of `|D|` over unflagged antennas, channels and receptors."""
    vals: list[np.ndarray] = []
    with open_ro_table(ct_path) as tb:
        for _spw, cols in _iter_caltable_spw(tb, ("CPARAM", "FLAG")):
            amp = np.abs(cols["CPARAM"])
            good = ~cols["FLAG"].astype(bool) & np.isfinite(amp)
            vals.append(amp[good].astype(np.float64))
    if not vals:
        return None, None
    allv = np.concatenate(vals)
    if allv.size == 0:
        return None, None
    return float(np.median(allv)), float(np.percentile(allv, 90.0))


def parallactic_angle_rad(ms_path: Path, field_id: int, times: np.ndarray) -> np.ndarray:
    """Feed position angle (parallactic angle + mean receptor-0 angle) at MS `TIME`s (s, UTC).

    Uses the mean `ANTENNA` position (geocentric latitude, as CASA does), the apparent `HADEC`
    of the field's `PHASE_DIR` at the first time, and sidereal rate thereafter. Matches CASA
    `applycal(parang=True)` to 0.04 deg on a 6 h VLA-D simulation.
    """
    import casatools

    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return np.empty(0, dtype=np.float64)

    with open_ro_table(ms_path / "ANTENNA") as tb:
        xyz = np.asarray(tb.getcol("POSITION"), dtype=np.float64).mean(axis=1)
    with open_ro_table(ms_path / "FIELD") as tb:
        pdir = np.asarray(tb.getcell("PHASE_DIR", int(field_id)), dtype=np.float64)
        ref = "J2000"
        with contextlib.suppress(Exception):
            ref = str(tb.getcolkeyword("PHASE_DIR", "MEASINFO").get("Ref", "J2000"))
    ra, dec = float(pdir[0, 0]), float(pdir[1, 0])

    receptor = 0.0
    if (ms_path / "FEED" / "table.dat").is_file():
        with open_ro_table(ms_path / "FEED") as tb:
            n = int(tb.nrows())
            if n > 0 and "RECEPTOR_ANGLE" in tb.colnames():
                angs = [
                    float(np.asarray(tb.getcell("RECEPTOR_ANGLE", i)).ravel()[0]) for i in range(n)
                ]
                receptor = float(np.mean(angs))

    me = casatools.measures()
    qa = casatools.quanta()
    try:
        pos_m = me.position(
            "ITRF",
            qa.quantity(float(xyz[0]), "m"),
            qa.quantity(float(xyz[1]), "m"),
            qa.quantity(float(xyz[2]), "m"),
        )
        # CASA's feed position angle uses the geocentric latitude of the ITRF position.
        lat = math.atan2(float(xyz[2]), math.hypot(float(xyz[0]), float(xyz[1])))
        t0 = float(np.min(times))
        me.doframe(me.epoch("UTC", qa.quantity(t0, "s")))
        me.doframe(pos_m)
        hadec = me.measure(
            me.direction(ref, qa.quantity(ra, "rad"), qa.quantity(dec, "rad")), "HADEC"
        )
        ha0 = float(hadec["m0"]["value"])
        dec_app = float(hadec["m1"]["value"])
    finally:
        with contextlib.suppress(Exception):
            me.done()
        with contextlib.suppress(Exception):
            qa.done()

    ha = ha0 + _OMEGA_SIDEREAL_RAD_S * (times - t0)
    chi = np.arctan2(
        np.sin(ha) * math.cos(lat),
        math.sin(lat) * math.cos(dec_app) - math.cos(lat) * math.sin(dec_app) * np.cos(ha),
    )
    return chi + receptor


def _corr_index(corr: list[int], code: int) -> int | None:
    return corr.index(code) if code in corr else None


def feed_frame_cross(
    vis: np.ndarray, corr: list[int], chi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return feed-frame `(cross_1, conj(cross_2), I)` from sky-frame corrected `vis[corr, chan, row]`."""
    cset = set(corr)
    if cset >= CIRCULAR_CORR_TYPES:
        i_rr, i_rl, i_lr, i_ll = (_corr_index(corr, c) for c in (5, 6, 7, 8))
        rot = np.exp(-2j * chi)[None, :]
        a = vis[i_rl] * rot
        b = np.conj(vis[i_lr]) * rot
        stokes_i = 0.5 * (vis[i_rr] + vis[i_ll])
        return a, b, stokes_i
    if cset >= LINEAR_CORR_TYPES:
        i_xx, i_xy, i_yx, i_yy = (_corr_index(corr, c) for c in (9, 10, 11, 12))
        c = np.cos(chi)[None, :]
        s = np.sin(chi)[None, :]
        diff = vis[i_xx] - vis[i_yy]
        xy_f = -c * s * diff + c * c * vis[i_xy] - s * s * vis[i_yx]
        yx_f = -c * s * diff + c * c * vis[i_yx] - s * s * vis[i_xy]
        stokes_i = 0.5 * (vis[i_xx] + vis[i_yy])
        return xy_f, np.conj(yx_f), stokes_i
    return None


def _fit_leakage(points: dict[str, np.ndarray], linear: bool) -> float | None:
    """Fit `y = pol(chi) + c_u` (global source term, per-unit leakage) and return rms debiased `|c_u|`."""
    y = points["y"]
    var = points["var"]
    unit = points["unit"]
    ok = np.isfinite(y.real) & np.isfinite(y.imag) & np.isfinite(var) & (var > 0.0)
    if not np.any(ok):
        return None
    y, var, unit = y[ok], var[ok], unit[ok]
    w = 1.0 / var
    uniq, inv = np.unique(unit, return_inverse=True)
    n_u = uniq.size
    w_u = np.bincount(inv, weights=w, minlength=n_u)

    def _wmean(v: np.ndarray) -> np.ndarray:
        if np.iscomplexobj(v):
            re = np.bincount(inv, weights=w * v.real, minlength=n_u)
            im = np.bincount(inv, weights=w * v.imag, minlength=n_u)
            return (re + 1j * im) / w_u
        return np.bincount(inv, weights=w * v, minlength=n_u) / w_u

    y_u = _wmean(y)
    dy = y - y_u[inv]
    if not linear:
        e = points["e"][ok]
        e_u = _wmean(e)
        de = e - e_u[inv]
        den = float(np.sum(w * np.abs(de) ** 2))
        m = complex(np.sum(w * np.conj(de) * dy) / den) if den > 1e-12 * float(np.sum(w)) else 0j
        c_u = y_u - m * e_u
    else:
        s2 = points["s2"][ok]
        c2 = points["c2"][ok]
        s2_u = _wmean(s2)
        c2_u = _wmean(c2)
        x1 = c2 - c2_u[inv]
        x2 = -(s2 - s2_u[inv])
        a_mat = np.array(
            [
                [np.sum(w * x1 * x1), np.sum(w * x1 * x2)],
                [np.sum(w * x1 * x2), np.sum(w * x2 * x2)],
            ]
        )
        rhs = np.array([np.sum(w * x1 * dy.real), np.sum(w * x2 * dy.real)])
        det = float(np.linalg.det(a_mat))
        scale = float(np.sum(w)) ** 2
        if det > 1e-12 * scale:
            u_val, q_val = np.linalg.solve(a_mat, rhs)
        else:
            u_val, q_val = 0.0, 0.0
        c_u = y_u - (u_val * c2_u - q_val * s2_u)
    debiased = np.abs(c_u) ** 2 - 1.0 / w_u
    return float(math.sqrt(max(float(np.mean(debiased)), 0.0)))


def measure_residual_leakage(
    ms_path: Path, field_id: int, *, chunk_size: int = 20_000
) -> tuple[dict[str, float], float | None]:
    """Per-SPW rms noise-debiased residual leakage `|c|` (fraction of I) and PA spread (deg).

    Cross-hand / I is vector averaged per baseline, hand and scan in the feed frame, then
    `cross / I = m e^{-2i chi} + c` (circular) or `U_psi / I + c` (linear) is fitted with one
    source term per SPW and one `c` per baseline and hand. `|c|^2` is debiased by its variance
    from the per-sample scatter.
    """
    ddid_spw = read_ddid_to_spw_map(ms_path)
    ddid_corr = read_ddid_corr_types(ms_path)

    with open_ro_table(ms_path) as tb:
        q = f"FIELD_ID == {int(field_id)} && ANTENNA1 != ANTENNA2 && !FLAG_ROW"
        sub = tb.query(q)
        try:
            all_times = np.asarray(sub.getcol("TIME"), dtype=np.float64) if sub.nrows() else None
        finally:
            with contextlib.suppress(Exception):
                sub.close()
            with contextlib.suppress(Exception):
                sub.done()
        if all_times is None or all_times.size == 0:
            return {}, None
        uniq_t = np.unique(all_times)
        chi_t = parallactic_angle_rad(ms_path, field_id, uniq_t)

        acc: dict[int, dict[tuple[int, int, int, int], np.ndarray]] = {}
        scan_chi: dict[int, list[float]] = {}
        linear_by_spw: dict[int, bool] = {}
        cols = ("CORRECTED_DATA", "FLAG", "TIME", "ANTENNA1", "ANTENNA2", "SCAN_NUMBER")
        for chunk in iter_ddid_chunks(tb, cols, query_expr=q, chunk_size=chunk_size):
            corr = ddid_corr.get(chunk.ddid, [])
            spw = ddid_spw.get(chunk.ddid, chunk.ddid)
            times = chunk.columns["TIME"].astype(np.float64)
            chi = np.interp(times, uniq_t, chi_t)
            vis = chunk.columns["CORRECTED_DATA"]
            res = feed_frame_cross(vis, corr, chi)
            if res is None:
                continue
            linear_by_spw[spw] = set(corr) >= LINEAR_CORR_TYPES
            a_x, b_x, stokes_i = res
            good = ~np.any(chunk.columns["FLAG"].astype(bool), axis=0)
            good &= np.isfinite(stokes_i.real) & np.isfinite(a_x.real) & np.isfinite(b_x.real)
            n_row = good.sum(axis=0).astype(np.float64)
            sum_i = np.sum(np.where(good, stokes_i, 0.0), axis=0)
            a1 = chunk.columns["ANTENNA1"].astype(np.int64)
            a2 = chunk.columns["ANTENNA2"].astype(np.int64)
            scans = chunk.columns["SCAN_NUMBER"].astype(np.int64)
            for sc in np.unique(scans):
                scan_chi.setdefault(int(sc), []).extend(chi[scans == sc].tolist())
            e_row = np.exp(-2j * chi)
            for hand, x in ((0, a_x), (1, b_x)):
                sx = np.sum(np.where(good, x, 0.0), axis=0)
                sx2 = np.sum(np.where(good, np.abs(x) ** 2, 0.0), axis=0)
                stats = np.stack(
                    [
                        n_row,
                        sx.real,
                        sx.imag,
                        sx2,
                        sum_i.real,
                        sum_i.imag,
                        n_row * e_row.real,
                        n_row * e_row.imag,
                        n_row * np.sin(2.0 * chi),
                        n_row * np.cos(2.0 * chi),
                    ],
                    axis=1,
                )
                spw_acc = acc.setdefault(spw, {})
                keys = np.stack([a1, a2, np.full_like(a1, hand), scans], axis=1)
                ukeys, inv = np.unique(keys, axis=0, return_inverse=True)
                summed = np.zeros((ukeys.shape[0], stats.shape[1]))
                np.add.at(summed, inv.ravel(), stats)
                for k_row, s_row in zip(ukeys, summed, strict=True):
                    key = tuple(int(v) for v in k_row)
                    if key in spw_acc:
                        spw_acc[key] = spw_acc[key] + s_row
                    else:
                        spw_acc[key] = s_row.copy()

    out: dict[str, float] = {}
    for spw, spw_acc in sorted(acc.items()):
        ys: list[complex] = []
        vs: list[float] = []
        us: list[int] = []
        es: list[complex] = []
        s2s: list[float] = []
        c2s: list[float] = []
        unit_ids: dict[tuple[int, int, int], int] = {}
        for (a1, a2, hand, _sc), s in spw_acc.items():
            n = float(s[0])
            if n < 2.0:
                continue
            sum_x = complex(s[1], s[2])
            sum_i = complex(s[4], s[5])
            if abs(sum_i) <= 0.0:
                continue
            mean_x = sum_x / n
            var_x = max(float(s[3]) / n - abs(mean_x) ** 2, 0.0) * n / (n - 1.0)
            mean_i = sum_i / n
            ys.append(sum_x / sum_i)
            vs.append(var_x / (n * abs(mean_i) ** 2))
            us.append(unit_ids.setdefault((a1, a2, hand), len(unit_ids)))
            es.append(complex(s[6], s[7]) / n)
            s2s.append(float(s[8]) / n)
            c2s.append(float(s[9]) / n)
        if not ys:
            continue
        pts = {
            "y": np.asarray(ys, dtype=np.complex128),
            "var": np.asarray(vs, dtype=np.float64),
            "unit": np.asarray(us, dtype=np.int64),
            "e": np.asarray(es, dtype=np.complex128),
            "s2": np.asarray(s2s, dtype=np.float64),
            "c2": np.asarray(c2s, dtype=np.float64),
        }
        val = _fit_leakage(pts, linear=linear_by_spw.get(spw, False))
        if val is not None and math.isfinite(val):
            out[str(spw)] = val

    pa_spread: float | None = None
    if scan_chi:
        means = []
        for sc in sorted(scan_chi):
            arr = np.asarray(scan_chi[sc])
            means.append(float(np.angle(np.mean(np.exp(1j * arr)))))
        unwrapped = np.unwrap(np.asarray(means))
        pa_spread = float(np.degrees(np.max(unwrapped) - np.min(unwrapped)))
    return out, pa_spread


def stokes_at_peak(
    planes: dict[str, np.ndarray], valid: np.ndarray | None = None
) -> dict[str, float] | None:
    """I, Q, U, V at the Stokes I peak and the robust Q/U plane noise (`1.4826 MAD`)."""
    i_pl = planes.get("I")
    q_pl = planes.get("Q")
    u_pl = planes.get("U")
    if i_pl is None or q_pl is None or u_pl is None:
        return None
    fin = np.isfinite(i_pl) & np.isfinite(q_pl) & np.isfinite(u_pl)
    if valid is not None:
        fin &= valid
    if int(np.sum(fin)) < 10:
        return None
    masked = np.where(fin, i_pl, -np.inf)
    px, py = np.unravel_index(int(np.argmax(masked)), i_pl.shape)

    def _mad_sigma(pl: np.ndarray) -> float:
        v = pl[fin]
        return float(1.4826 * np.median(np.abs(v - np.median(v))))

    v_pl = planes.get("V")
    return {
        "I": float(i_pl[px, py]),
        "Q": float(q_pl[px, py]),
        "U": float(u_pl[px, py]),
        "V": float(v_pl[px, py])
        if v_pl is not None and np.isfinite(v_pl[px, py])
        else float("nan"),
        "sigma_qu": math.sqrt(0.5 * (_mad_sigma(q_pl) ** 2 + _mad_sigma(u_pl) ** 2)),
        "px": int(px),
        "py": int(py),
    }


def pol_quantities(st: dict[str, float]) -> tuple[float | None, float | None, float | None]:
    """`(fracpol, evpa_deg, v_over_i)`; fracpol is Wardle-Kronberg debiased `sqrt(P^2 - sigma^2) / I`."""
    i_val = st["I"]
    if not math.isfinite(i_val) or i_val <= 0.0:
        return None, None, None
    p2 = st["Q"] ** 2 + st["U"] ** 2 - st["sigma_qu"] ** 2
    fracpol = math.sqrt(max(p2, 0.0)) / i_val
    evpa = 0.5 * math.degrees(math.atan2(st["U"], st["Q"]))
    v_over_i = st["V"] / i_val if math.isfinite(st["V"]) else None
    return fracpol, evpa, v_over_i


def _read_stokes_planes(img_path: Path) -> dict[str, np.ndarray]:
    """Channel-averaged (`nanmean`, pixel mask honoured) 2D planes per Stokes label."""
    import casatools

    ia = casatools.image()
    opened = False
    try:
        opened = bool(ia.open(str(img_path)))
        if not opened:
            raise RuntimeError(f"casatools.image.open returned False for {img_path}")
        shape = [int(x) for x in ia.shape()]
        cs = ia.coordsys()
        try:
            stokes = [str(s) for s in cs.stokes()]
            names = [str(n) for n in cs.names()]
        finally:
            with contextlib.suppress(Exception):
                cs.done()
        st_ax = next((i for i, n in enumerate(names) if n.lower() == "stokes"), None)
        sp_ax = next((i for i, n in enumerate(names) if n.lower() == "frequency"), None)
        if st_ax is None or len(shape) < 3:
            return {}
        nchan = shape[sp_ax] if sp_ax is not None else 1
        sums: dict[str, np.ndarray] = {}
        counts: dict[str, np.ndarray] = {}
        for ch in range(nchan):
            blc = [0] * len(shape)
            trc = [s - 1 for s in shape]
            if sp_ax is not None:
                blc[sp_ax] = ch
                trc[sp_ax] = ch
            arr = np.asarray(ia.getchunk(blc=blc, trc=trc), dtype=np.float64)
            msk = np.asarray(ia.getchunk(blc=blc, trc=trc, getmask=True), dtype=bool)
            for si, lab in enumerate(stokes):
                idx: list[Any] = [slice(None)] * len(shape)
                idx[st_ax] = si
                if sp_ax is not None:
                    idx[sp_ax] = 0
                pl = arr[tuple(idx)]
                pm = msk[tuple(idx)]
                while pl.ndim > 2:
                    pl = pl[..., 0]
                    pm = pm[..., 0]
                ok = pm & np.isfinite(pl)
                sums[lab] = sums.get(lab, 0.0) + np.where(ok, pl, 0.0)
                counts[lab] = counts.get(lab, 0.0) + ok.astype(np.float64)
        out: dict[str, np.ndarray] = {}
        for lab, s in sums.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                out[lab] = np.where(counts[lab] > 0, s / np.maximum(counts[lab], 1.0), np.nan)
        return out
    finally:
        if opened:
            with contextlib.suppress(Exception):
                ia.close()
        with contextlib.suppress(Exception):
            ia.done()


def _image_stokes_labels(img_path: Path) -> list[str]:
    import casatools

    ia = casatools.image()
    opened = False
    try:
        opened = bool(ia.open(str(img_path)))
        if not opened:
            return []
        cs = ia.coordsys()
        try:
            return [str(s) for s in cs.stokes()]
        finally:
            with contextlib.suppress(Exception):
                cs.done()
    except Exception:
        return []
    finally:
        if opened:
            with contextlib.suppress(Exception):
                ia.close()
        with contextlib.suppress(Exception):
            ia.done()


def discover_iquv_image(workspace_dir: Path, *, max_depth: int = 3) -> Path | None:
    """Newest CASA `*.image` (not `.pbcor`) whose Stokes axis holds I, Q and U."""
    found: list[tuple[float, Path]] = []

    def _scan(cur: Path, depth: int) -> None:
        if depth > max_depth or not cur.is_dir():
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for entry in entries:
            low = entry.name.lower()
            if entry.name.startswith(".") or not entry.is_dir() or low.endswith(".ms"):
                continue
            if (entry / "table.dat").is_file():
                if low.endswith(".image") and "pbcor" not in low:
                    labs = _image_stokes_labels(entry)
                    if {"I", "Q", "U"} <= set(labs):
                        with contextlib.suppress(OSError):
                            found.append(((entry / "table.dat").stat().st_mtime, entry))
                continue
            _scan(entry, depth + 1)

    _scan(Path(workspace_dir), 0)
    if not found:
        return None
    return max(found, key=lambda t: t[0])[1]


def _pol_tclean_child_entry(payload_json_path: str) -> None:
    """Child-process entrypoint: `mstransform` + IQUV `tclean` per job, Stokes at the I peak."""
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import casatasks

    req_path = Path(payload_json_path)
    req = json.loads(req_path.read_text(encoding="utf-8"))
    work_dir = req_path.parent
    os.chdir(work_dir)
    results: dict[str, Any] = {}
    try:
        for job in req["jobs"]:
            name = str(job["name"])
            sub_ms = work_dir / f"{name}.ms"
            prefix = work_dir / f"{name}_iquv"
            try:
                casatasks.mstransform(
                    vis=str(req["ms_path"]),
                    outputvis=str(sub_ms),
                    field=str(job["field"]),
                    spw=str(job.get("spw", "")),
                    datacolumn="corrected",
                )
                with open_ro_table(sub_ms) as tb:
                    uvw = np.asarray(tb.getcol("UVW"), dtype=np.float64)
                with open_ro_table(sub_ms / "SPECTRAL_WINDOW") as tb:
                    f_max = max(
                        float(np.max(np.asarray(tb.getcell("CHAN_FREQ", i))))
                        for i in range(int(tb.nrows()))
                    )
                uv_max = float(np.max(np.hypot(uvw[0], uvw[1])))
                if uv_max <= 0.0 or f_max <= 0.0:
                    raise RuntimeError("Degenerate uv coverage or frequency")
                theta_rad = 299792458.0 / (f_max * uv_max)
                cell_arcsec = math.degrees(theta_rad) * 3600.0 / 5.0
                imsize = int(req.get("imsize", 128))
                casatasks.tclean(
                    vis=str(sub_ms),
                    imagename=str(prefix),
                    datacolumn="data",
                    stokes="IQUV",
                    specmode="mfs",
                    gridder="standard",
                    deconvolver="hogbom",
                    imsize=[imsize, imsize],
                    cell=[f"{cell_arcsec:.6f}arcsec", f"{cell_arcsec:.6f}arcsec"],
                    weighting="briggs",
                    robust=0.5,
                    niter=int(req.get("niter", 500)),
                    threshold="0Jy",
                    nsigma=3.0,
                    pblimit=-0.01,
                    pbcor=False,
                    savemodel="none",
                    interactive=False,
                )
                planes = _read_stokes_planes(Path(f"{prefix}.image"))
                st = stokes_at_peak(planes)
                results[name] = st if st is not None else {"error": "no finite IQUV peak"}
            except Exception as exc:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                shutil.rmtree(sub_ms, ignore_errors=True)
                for p in work_dir.glob(f"{name}_iquv.*"):
                    shutil.rmtree(p, ignore_errors=True)
        Path(req["out_json"]).write_text(json.dumps(results, allow_nan=True), encoding="utf-8")
    finally:
        with contextlib.suppress(Exception):
            casatasks.clearstat()


def run_pol_tclean_jobs(
    ms_path: Path,
    jobs: list[dict[str, str]],
    scratch_root: Path | None,
    *,
    timeout_sec: float = 1800.0,
) -> tuple[dict[str, Any], float]:
    """Run `_pol_tclean_child_entry` in a child process; return `(results, wall_sec)`."""
    resolved = resolve_scratch_root(scratch_root)
    work = Path(tempfile.mkdtemp(prefix="verifier_poltclean_", dir=str(resolved)))
    t0 = time.monotonic()
    try:
        req_json = work / "req.json"
        out_json = work / "out.json"
        req_json.write_text(
            json.dumps(
                {"ms_path": str(Path(ms_path).resolve()), "jobs": jobs, "out_json": str(out_json)}
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["TMPDIR"] = str(work)
        (work / "mplconfig").mkdir(exist_ok=True)
        env["MPLCONFIGDIR"] = str(work / "mplconfig")
        env["OMP_WAIT_POLICY"] = "PASSIVE"
        env["OPENBLAS_NUM_THREADS"] = "1"
        if not env.get("CASASITECONFIG", "").strip() and Path("/etc/casa/config.py").is_file():
            env["CASASITECONFIG"] = "/etc/casa/config.py"
        src_root = str(Path(__file__).resolve().parents[3])
        prev_py = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{src_root}:{prev_py}" if prev_py else src_root
        cmd = [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from radio_bench.grading.extractors.polcal import _pol_tclean_child_entry; "
                "_pol_tclean_child_entry(sys.argv[1])"
            ),
            str(req_json),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(work),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"_error": f"pol tclean timed out after {timeout_sec}s"}, time.monotonic() - t0
        if proc.returncode != 0 or not out_json.is_file():
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return {"_error": f"pol tclean exited {proc.returncode}: {tail}"}, time.monotonic() - t0
        return json.loads(out_json.read_text(encoding="utf-8")), time.monotonic() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _pick_cal_ms(ws: Path, field_name: str) -> Path | None:
    for cand in (ws / "calibrators.ms", ws / "input.ms"):
        try:
            if ms_has_field_with_column(cand, field_name, "CORRECTED_DATA"):
                return cand
        except Exception:
            continue
    return None


def _field_spws(ms_path: Path, field_id: int) -> list[int]:
    ddid_spw = read_ddid_to_spw_map(ms_path)
    with open_ro_table(ms_path) as tb:
        sub = tb.query(f"FIELD_ID == {int(field_id)}")
        try:
            ddids = np.unique(np.asarray(sub.getcol("DATA_DESC_ID"))) if sub.nrows() else []
        finally:
            with contextlib.suppress(Exception):
                sub.close()
            with contextlib.suppress(Exception):
                sub.done()
    return sorted({ddid_spw.get(int(d), int(d)) for d in ddids})


def extract_polcal(
    workspace_dir: Path,
    extract_config: ExtractConfig,
    ref_arrays_dir: Path | None = None,
    *,
    scratch_root: Path | None = None,
    table_locked: bool = False,
    run_tclean: bool = True,
) -> tuple[dict[str, ObservableRecord], list[str]]:
    """Extract raw polarization calibration observables from `/workspace` (zero dataset branches)."""
    ws = Path(workspace_dir)
    roles = extract_config.roles
    errors: list[str] = []
    obs: dict[str, ObservableRecord] = {}

    def _na(key: str, unit: str | None, prov: str | None = None) -> None:
        obs[key] = ObservableRecord(value=None, status="not_applicable", unit=unit, provenance=prov)

    if table_locked or any(
        (ws / n / "table.dat").is_file() and check_table_multiused(ws / n)
        for n in ("input.ms", "calibrators.ms")
    ):
        for key, unit in POLCAL_OBSERVABLE_KEYS:
            obs[key] = ObservableRecord(
                value=None, status="locked_or_unreadable", unit=unit, provenance="workspace"
            )
        return obs, errors

    # 1. Caltables by VisCal keyword
    cts = discover_caltables_by_viscal(ws)
    kc = _latest_caltable(cts, "Kcross")
    dt = _latest_caltable(cts, "D")
    if kc is not None:
        try:
            kns = measure_kcross_ns(kc.path)
            obs["pol.kcross_ns"] = ObservableRecord(
                value=kns or None,
                status="measured" if kns else "extractor_error",
                unit="ns",
                provenance=f"{kc.path.name}::FPARAM",
            )
        except Exception as exc:
            errors.append(f"Kcross read failed: {type(exc).__name__}: {exc}")
            obs["pol.kcross_ns"] = ObservableRecord(value=None, status="extractor_error", unit="ns")
    else:
        obs["pol.kcross_ns"] = ObservableRecord(value=None, status="missing_artifact", unit="ns")
    if dt is not None:
        try:
            d_med, d_p90 = measure_dterm_amps(dt.path)
        except Exception as exc:
            errors.append(f"D-term read failed: {type(exc).__name__}: {exc}")
            d_med, d_p90 = None, None
        prov = f"{dt.path.name}::CPARAM"
        obs["pol.dterm_amp_median"] = finite_observable(
            d_med, provenance=prov, missing_status="extractor_error"
        )
        obs["pol.dterm_amp_p90"] = finite_observable(
            d_p90, provenance=prov, missing_status="extractor_error"
        )
    else:
        for key in ("pol.dterm_amp_median", "pol.dterm_amp_p90"):
            obs[key] = ObservableRecord(value=None, status="missing_artifact")

    # 2. Residual leakage on the leakage calibrator
    leak_name = roles.pol_leakage_cal[0].strip() if roles.pol_leakage_cal else ""
    leak_ms = _pick_cal_ms(ws, leak_name) if leak_name else None
    if not leak_name:
        _na("pol.residual_leakage_frac", None)
        _na("pol.leakcal_pa_spread_deg", "deg")
    elif leak_ms is None:
        for key, unit in (
            ("pol.residual_leakage_frac", None),
            ("pol.leakcal_pa_spread_deg", "deg"),
        ):
            obs[key] = ObservableRecord(value=None, status="missing_artifact", unit=unit)
    else:
        prov = f"{leak_ms.name}::CORRECTED_DATA[{leak_name}]"
        try:
            fid = resolve_field_id_by_name(leak_ms, leak_name)
            leak, pa_spread = measure_residual_leakage(leak_ms, int(fid))
            obs["pol.residual_leakage_frac"] = ObservableRecord(
                value=leak or None,
                status="measured" if leak else "extractor_error",
                provenance=prov,
            )
            obs["pol.leakcal_pa_spread_deg"] = finite_observable(
                pa_spread, unit="deg", provenance=prov, missing_status="extractor_error", ndigits=4
            )
        except Exception as exc:
            errors.append(f"Residual leakage failed: {type(exc).__name__}: {exc}")
            for key, unit in (
                ("pol.residual_leakage_frac", None),
                ("pol.leakcal_pa_spread_deg", "deg"),
            ):
                obs[key] = ObservableRecord(value=None, status="extractor_error", unit=unit)

    # 3. Verifier-side IQUV tclean on the angle calibrator (per SPW) and phase calibrator (pooled)
    angle_name = roles.pol_angle_cal[0].strip() if roles.pol_angle_cal else ""
    phase_name = roles.phase_cal[0].strip() if roles.phase_cal else ""
    wall_total = 0.0
    ran_tclean = False
    for role_name, label in ((angle_name, "anglecal"), (phase_name, "phasecal")):
        keys = (
            (f"pol.{label}_evpa_deg", "deg"),
            (f"pol.{label}_fracpol", None),
        )
        if not role_name or not run_tclean:
            for key, unit in keys:
                _na(key, unit)
            continue
        cal_ms = _pick_cal_ms(ws, role_name)
        if cal_ms is None:
            for key, unit in keys:
                obs[key] = ObservableRecord(value=None, status="missing_artifact", unit=unit)
            continue
        fid = resolve_field_id_by_name(cal_ms, role_name)
        if label == "anglecal":
            jobs = [
                {"name": f"anglecal_spw{s}", "field": role_name, "spw": str(s)}
                for s in _field_spws(cal_ms, int(fid))
            ]
        else:
            jobs = [{"name": "phasecal_all", "field": role_name, "spw": ""}]
        results, wall = run_pol_tclean_jobs(cal_ms, jobs, scratch_root)
        wall_total += wall
        ran_tclean = True
        if "_error" in results:
            errors.append(f"{label} IQUV tclean failed: {results['_error']}")
        prov = f"verifier_tclean IQUV {cal_ms.name}::CORRECTED_DATA[{role_name}]"
        evpa_d: dict[str, float] = {}
        frac_d: dict[str, float] = {}
        for job in jobs:
            st = results.get(job["name"])
            if not isinstance(st, dict) or "I" not in st:
                if isinstance(st, dict) and "error" in st:
                    errors.append(f"{job['name']}: {st['error']}")
                continue
            frac, evpa, _v = pol_quantities(st)
            key = job["spw"] if label == "anglecal" else "all"
            if frac is not None and math.isfinite(frac):
                frac_d[key] = frac
            if evpa is not None and math.isfinite(evpa):
                evpa_d[key] = evpa
        if label == "anglecal":
            obs["pol.anglecal_evpa_deg"] = ObservableRecord(
                value=evpa_d or None,
                status="measured" if evpa_d else "extractor_error",
                unit="deg",
                provenance=prov,
            )
            obs["pol.anglecal_fracpol"] = ObservableRecord(
                value=frac_d or None,
                status="measured" if frac_d else "extractor_error",
                provenance=prov,
            )
        else:
            obs["pol.phasecal_evpa_deg"] = finite_observable(
                evpa_d.get("all"), unit="deg", provenance=prov, missing_status="extractor_error"
            )
            obs["pol.phasecal_fracpol"] = finite_observable(
                frac_d.get("all"), provenance=prov, missing_status="extractor_error"
            )
    obs["pol.verifier_tclean_wall_sec"] = (
        finite_observable(wall_total, unit="s", provenance="verifier_tclean IQUV", ndigits=3)
        if ran_tclean
        else ObservableRecord(value=None, status="not_applicable", unit="s")
    )

    # 4. Target polarization from the agent's IQUV image
    iquv = discover_iquv_image(ws)
    if iquv is None:
        for key, unit in (
            ("pol.target_fracpol", None),
            ("pol.target_evpa_deg", "deg"),
            ("pol.target_v_over_i", None),
        ):
            obs[key] = ObservableRecord(value=None, status="missing_artifact", unit=unit)
    else:
        prov = iquv.name
        frac = evpa = v_over_i = None
        try:
            st = stokes_at_peak(_read_stokes_planes(iquv))
            if st is not None:
                frac, evpa, v_over_i = pol_quantities(st)
        except Exception as exc:
            errors.append(f"IQUV image read failed: {type(exc).__name__}: {exc}")
        obs["pol.target_fracpol"] = finite_observable(
            frac, provenance=prov, missing_status="extractor_error"
        )
        obs["pol.target_evpa_deg"] = finite_observable(
            evpa, unit="deg", provenance=prov, missing_status="extractor_error"
        )
        obs["pol.target_v_over_i"] = finite_observable(
            v_over_i, provenance=prov, missing_status="extractor_error"
        )
    return obs, errors
