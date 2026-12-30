"""Pure metric extractor for the `selfcal` stage (zero dataset branches).

Pairs the first-pass image set `{stem}` with the self-calibrated set `{stem}_sc{N}` found by
`discover_image_sets`, measures both on one shared off-source mask, and reads the target-only
phase gain table (VisCal `G Jones`/`T Jones` whose solutions are all on target fields).
Emits measurements only; no pass/fail tolerances live here.
"""

from __future__ import annotations

import contextlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from radio_bench.grading.extractors.common import (
    DiscoveredCaltable,
    check_table_multiused,
    discover_caltables_by_viscal,
    natural_thermal_noise_jy,
    open_ro_table,
    parse_sky_coord_rad,
    read_ddid_corr_types,
    resolve_field_ids_by_names,
    thermal_floor_ratio,
)
from radio_bench.grading.extractors.image import (
    DiscoveredImageSet,
    discover_image_sets,
    offsource_mask,
    pb_valid_masks,
    read_image_2d,
    sky_to_pix,
)
from radio_bench.grading.extractors.polcal import LINEAR_CORR_TYPES
from radio_bench.grading.schema import ExtractConfig, ObservableRecord, finite_observable

SELFCAL_OBSERVABLE_KEYS: tuple[tuple[str, str | None], ...] = (
    ("selfcal.rms_before_jy", "Jy/beam"),
    ("selfcal.rms_after_jy", "Jy/beam"),
    ("selfcal.rms_ratio", None),
    ("selfcal.dr_ratio", None),
    ("selfcal.peak_ratio", None),
    ("selfcal.integrated_flux_ratio", None),
    ("selfcal.after_rms_over_thermal_floor", None),
    ("selfcal.phase_noise_ratio", None),
    ("selfcal.amp_dev_from_unity_max", None),
    ("selfcal.solution_flagged_frac", None),
    ("selfcal.pol_phase_diff_deg", "deg"),
)

_SC_STEM_RE = re.compile(r"^(?P<base>.+)_sc(?P<n>\d+)$")


def pair_selfcal_images(
    sets: list[DiscoveredImageSet],
) -> tuple[DiscoveredImageSet, DiscoveredImageSet] | None:
    """Return `(before, after)` for the highest `_scN` stem whose base stem is also present."""
    by_prefix = {s.prefix: s for s in sets}
    best: tuple[int, DiscoveredImageSet, DiscoveredImageSet] | None = None
    for s in sets:
        p = Path(s.prefix)
        m = _SC_STEM_RE.match(p.name)
        if not m:
            continue
        base = by_prefix.get(str(p.parent / m.group("base")))
        if base is None:
            continue
        n = int(m.group("n"))
        if best is None or n > best[0]:
            best = (n, base, s)
    return (best[1], best[2]) if best else None


def _read_set(s: DiscoveredImageSet) -> dict[str, Any]:
    img, img_m, hdr = read_image_2d(s.image_path, need_header=True)
    out: dict[str, Any] = {"img": img, "img_m": img_m, "hdr": hdr}
    for key, path in (
        ("pb", s.pb_path),
        ("res", s.residual_path),
        ("mod", s.model_path),
        ("pbcor", s.pbcor_path),
    ):
        if path is not None:
            arr, msk, _ = read_image_2d(path)
            out[key], out[f"{key}_m"] = arr, msk
        else:
            out[key], out[f"{key}_m"] = None, None
    return out


def measure_image_pair(
    before: DiscoveredImageSet, after: DiscoveredImageSet, geom: Any
) -> dict[str, float | None]:
    """rms, peak, DR and integrated flux of both sets on one shared off-source mask."""
    b = _read_set(before)
    a = _read_set(after)
    hdr = b["hdr"]
    shape = b["img"].shape
    if a["img"].shape != shape or b["res"] is None or a["res"] is None:
        raise ValueError("Before/after image shapes differ or a residual is missing")
    pb_cut = float(geom.pb_mask_min)
    _gate_b, valid_b = pb_valid_masks(
        b["img"],
        b["img_m"],
        b["pb"],
        b["pb_m"],
        b["pbcor"],
        b["pbcor_m"],
        b["res"],
        b["res_m"],
        pb_cut,
    )
    _gate_a, valid_a = pb_valid_masks(
        a["img"],
        a["img_m"],
        a["pb"],
        a["pb_m"],
        a["pbcor"],
        a["pbcor_m"],
        a["res"],
        a["res_m"],
        pb_cut,
    )
    valid = valid_b & valid_a
    if int(np.sum(valid)) < 100:
        raise ValueError("Fewer than 100 shared valid pixels inside the primary beam")

    model_union = None
    if b["mod"] is not None and a["mod"] is not None:
        model_union = np.abs(b["mod"]) + np.abs(a["mod"])
    nx, ny = shape
    ix, iy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="ij")
    cell_x, cell_y = float(hdr["cell_x_arcsec"]), float(hdr["cell_y_arcsec"])
    ap_dists: list[tuple[Any, np.ndarray]] = []
    for ap in geom.source_apertures:
        ra_r, dec_r = parse_sky_coord_rad(ap.ra, ap.dec)
        ap_px, ap_py = sky_to_pix(hdr, ra_r, dec_r)
        ap_dists.append((ap, np.hypot((ix - ap_px) * cell_x, (iy - ap_py) * cell_y)))
    off = offsource_mask(valid, b["img"], model_union, hdr, geom, ap_dists)
    if int(np.sum(off)) < 20:
        raise ValueError("Fewer than 20 shared off-source pixels")

    beam_pix = (math.pi * hdr["b_major_arcsec"] * hdr["b_minor_arcsec"]) / (
        4.0 * math.log(2.0) * max(cell_x * cell_y, 1e-24)
    )
    out: dict[str, float | None] = {"n_off_beams": float(np.sum(off)) / beam_pix}
    ext = [(ap, d) for ap, d in ap_dists if ap.kind in ("extended", "region")]
    for tag, d in (("before", b), ("after", a)):
        rms = float(np.sqrt(np.mean(d["res"][off] ** 2)))
        peak = float(np.nanmax(d["img"][valid]))
        out[f"rms_{tag}"] = rms
        out[f"peak_{tag}"] = peak
        out[f"dr_{tag}"] = peak / rms if rms > 0.0 else None
        flux: float | None = None
        if ext and d["pbcor"] is not None:
            sel = valid & (ext[0][1] <= float(ext[0][0].radius_arcsec))
            flux = float(np.sum(d["pbcor"][sel]) / beam_pix) if np.any(sel) else None
        elif d["mod"] is not None:
            flux = float(np.sum(d["mod"][valid]))
        out[f"flux_{tag}"] = flux
    out["flux_from"] = 1.0 if ext else 0.0
    return out


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0.0:
        return None
    return float(num / den)


def _caltable_field_names(ct_path: Path, field_ids: np.ndarray) -> set[str]:
    if not (ct_path / "FIELD" / "table.dat").is_file():
        return set()
    with open_ro_table(ct_path / "FIELD") as tf:
        names = [str(x).strip().upper() for x in tf.getcol("NAME")]
    return {names[int(f)] for f in np.unique(field_ids) if 0 <= int(f) < len(names)}


def find_target_gain_table(
    cts: list[DiscoveredCaltable], target_names: list[str]
) -> DiscoveredCaltable | None:
    """Newest `G`-role caltable whose solution fields are all targets (by caltable `FIELD` name)."""
    wanted = {t.strip().upper() for t in target_names if t.strip()}
    hits: list[tuple[float, DiscoveredCaltable]] = []
    for ct in cts:
        if ct.role != "G":
            continue
        try:
            with open_ro_table(ct.path) as tb:
                if int(tb.nrows()) == 0 or "CPARAM" not in tb.colnames():
                    continue
                fids = np.asarray(tb.getcol("FIELD_ID"))
            names = _caltable_field_names(ct.path, fids)
            if names and names <= wanted:
                hits.append(((ct.path / "table.dat").stat().st_mtime, ct))
        except Exception:
            continue
    return max(hits, key=lambda t: t[0])[1] if hits else None


def measure_gain_table(ct_path: Path) -> dict[str, float | None]:
    """Phase-step noise ratio, max `||g| - 1|` and flagged fraction from `CPARAM`, `SNR`, `FLAG`.

    `phase_noise_ratio = rms(dphi) / (sqrt(2) * median(1 / SNR))`, with `dphi` the wrapped phase
    step between consecutive solution intervals per antenna, SPW, receptor and channel. A series
    whose unflagged phases are all exactly zero (the reference antenna) is excluded.
    """
    dphi_all: list[np.ndarray] = []
    inv_snr: list[np.ndarray] = []
    amp_dev: list[np.ndarray] = []
    pol_diff: list[np.ndarray] = []
    n_flag = 0
    n_tot = 0
    with open_ro_table(ct_path) as tb:
        spws = sorted(int(s) for s in np.unique(np.asarray(tb.getcol("SPECTRAL_WINDOW_ID"))))
        for spw in spws:
            sub = tb.query(f"SPECTRAL_WINDOW_ID == {spw}")
            try:
                cp = np.asarray(sub.getcol("CPARAM"))
                flg = np.asarray(sub.getcol("FLAG"), dtype=bool)
                snr = np.asarray(sub.getcol("SNR"), dtype=np.float64)
                ant = np.asarray(sub.getcol("ANTENNA1"), dtype=np.int64)
                tim = np.asarray(sub.getcol("TIME"), dtype=np.float64)
            finally:
                with contextlib.suppress(Exception):
                    sub.close()
                with contextlib.suppress(Exception):
                    sub.done()
            n_flag += int(np.sum(flg))
            n_tot += int(flg.size)
            good = ~flg & np.isfinite(cp.real) & np.isfinite(cp.imag)
            amp_dev.append(np.abs(np.abs(cp[good]) - 1.0))
            ok_snr = good & np.isfinite(snr) & (snr > 0.0)
            inv_snr.append(1.0 / snr[ok_snr])
            if cp.shape[0] >= 2:
                both = good[0] & good[-1]
                d = np.angle(cp[0] * np.conj(cp[-1]))[both]
                nonref = np.abs(np.angle(cp[0][both])) > 0.0
                pol_diff.append(np.abs(d[nonref]))
            for a in np.unique(ant):
                rows = np.flatnonzero(ant == a)
                rows = rows[np.argsort(tim[rows], kind="stable")]
                for p in range(cp.shape[0]):
                    for c in range(cp.shape[1]):
                        g = good[p, c, rows]
                        z = cp[p, c, rows][g]
                        if z.size < 2 or np.all(np.angle(z) == 0.0):
                            continue
                        dphi_all.append(np.angle(z[1:] * np.conj(z[:-1])))
    out: dict[str, float | None] = {
        "solution_flagged_frac": (n_flag / n_tot) if n_tot else None,
        "amp_dev_from_unity_max": None,
        "phase_noise_ratio": None,
        "pol_phase_diff_deg": None,
    }
    ad = np.concatenate(amp_dev) if amp_dev else np.empty(0)
    if ad.size:
        out["amp_dev_from_unity_max"] = float(np.max(ad))
    dp = np.concatenate(dphi_all) if dphi_all else np.empty(0)
    isn = np.concatenate(inv_snr) if inv_snr else np.empty(0)
    if dp.size and isn.size:
        den = math.sqrt(2.0) * float(np.median(isn))
        if den > 0.0:
            out["phase_noise_ratio"] = float(math.sqrt(float(np.mean(dp**2))) / den)
    pdiff = np.concatenate(pol_diff) if pol_diff else np.empty(0)
    if pdiff.size:
        out["pol_phase_diff_deg"] = float(np.degrees(np.median(pdiff)))
    return out


def _ms_is_linear(ms_path: Path) -> bool:
    corr = read_ddid_corr_types(ms_path)
    return any(set(c) & LINEAR_CORR_TYPES for c in corr.values())


def extract_selfcal(
    workspace_dir: Path,
    extract_config: ExtractConfig,
    ref_arrays_dir: Path | None = None,
    *,
    table_locked: bool = False,
) -> tuple[dict[str, ObservableRecord], list[str]]:
    """Extract raw self-calibration observables from `/workspace` (zero dataset branches)."""
    ws = Path(workspace_dir)
    input_ms = ws / "input.ms"
    geom = extract_config.geometry
    errors: list[str] = []
    obs: dict[str, ObservableRecord] = {}

    if table_locked or ((input_ms / "table.dat").is_file() and check_table_multiused(input_ms)):
        for key, unit in SELFCAL_OBSERVABLE_KEYS:
            obs[key] = ObservableRecord(
                value=None, status="locked_or_unreadable", unit=unit, provenance="workspace"
            )
        return obs, errors

    # 1. Before / after image pair on one shared off-source mask
    img_keys = SELFCAL_OBSERVABLE_KEYS[:7]
    pair = pair_selfcal_images(discover_image_sets(ws))
    if pair is None:
        errors.append("No `{stem}` + `{stem}_scN` image pair found in /workspace")
        for key, unit in img_keys:
            obs[key] = ObservableRecord(value=None, status="missing_artifact", unit=unit)
    else:
        before, after = pair
        prov = f"{Path(before.prefix).name} vs {Path(after.prefix).name}"
        locked = [
            p
            for s in pair
            for p in (s.image_path, s.residual_path, s.model_path, s.pb_path, s.pbcor_path)
            if p is not None and check_table_multiused(p)
        ]
        if locked:
            errors.extend(f"Active casacore write lock on {p}" for p in locked)
            for key, unit in img_keys:
                obs[key] = ObservableRecord(value=None, status="locked_or_unreadable", unit=unit)
        else:
            m: dict[str, float | None] | None = None
            try:
                m = measure_image_pair(before, after, geom)
            except Exception as exc:
                errors.append(f"Selfcal image comparison failed: {type(exc).__name__}: {exc}")
            if m is None:
                for key, unit in img_keys:
                    obs[key] = ObservableRecord(value=None, status="extractor_error", unit=unit)
            else:
                obs["selfcal.rms_before_jy"] = finite_observable(
                    m["rms_before"],
                    unit="Jy/beam",
                    provenance=prov,
                    missing_status="extractor_error",
                )
                obs["selfcal.rms_after_jy"] = finite_observable(
                    m["rms_after"],
                    unit="Jy/beam",
                    provenance=prov,
                    missing_status="extractor_error",
                )
                for key, num, den in (
                    ("rms_ratio", "rms_after", "rms_before"),
                    ("dr_ratio", "dr_after", "dr_before"),
                    ("peak_ratio", "peak_after", "peak_before"),
                    ("integrated_flux_ratio", "flux_after", "flux_before"),
                ):
                    obs[f"selfcal.{key}"] = finite_observable(
                        _ratio(m[num], m[den]), provenance=prov, missing_status="extractor_error"
                    )
                sigma_nat: float | None = None
                tgt_fids = resolve_field_ids_by_names(input_ms, extract_config.roles.target_fields)
                if tgt_fids:
                    try:
                        sigma_nat, _ = natural_thermal_noise_jy(input_ms, tgt_fids)
                    except Exception as exc:
                        errors.append(f"Thermal noise estimate failed: {type(exc).__name__}: {exc}")
                floor = thermal_floor_ratio(m["rms_after"], sigma_nat, m["n_off_beams"])
                obs["selfcal.after_rms_over_thermal_floor"] = (
                    finite_observable(floor, provenance=f"{Path(after.prefix).name} vs input.ms")
                    if floor is not None
                    else ObservableRecord(value=None, status="not_applicable")
                )

    # 2. Target-only phase gain table
    tab_keys = SELFCAL_OBSERVABLE_KEYS[7:]
    target_names = extract_config.roles.target_fields
    ct = find_target_gain_table(discover_caltables_by_viscal(ws), target_names)
    if ct is None:
        errors.append("No target-only G-type caltable (selfcal solutions) found")
        for key, unit in tab_keys:
            obs[key] = ObservableRecord(value=None, status="missing_artifact", unit=unit)
        return obs, errors
    prov_ct = f"{ct.path.name}::CPARAM"
    try:
        g = measure_gain_table(ct.path)
    except Exception as exc:
        errors.append(f"Selfcal gain table read failed: {type(exc).__name__}: {exc}")
        for key, unit in tab_keys:
            obs[key] = ObservableRecord(value=None, status="extractor_error", unit=unit)
        return obs, errors
    for key in ("phase_noise_ratio", "amp_dev_from_unity_max", "solution_flagged_frac"):
        obs[f"selfcal.{key}"] = finite_observable(
            g[key], provenance=prov_ct, missing_status="extractor_error"
        )
    linear = False
    with contextlib.suppress(Exception):
        linear = (input_ms / "table.dat").is_file() and _ms_is_linear(input_ms)
    obs["selfcal.pol_phase_diff_deg"] = (
        finite_observable(
            g["pol_phase_diff_deg"],
            unit="deg",
            provenance=prov_ct,
            missing_status="extractor_error",
        )
        if linear
        else ObservableRecord(value=None, status="not_applicable", unit="deg", provenance=prov_ct)
    )
    return obs, errors
