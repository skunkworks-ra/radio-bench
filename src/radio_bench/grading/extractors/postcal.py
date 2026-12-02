"""Pure metric extractor for the `postcal` stage (zero dataset branches).

Target fields, parallel hands only, `CORRECTED_DATA` + `FLAG` of `input.ms`, per SPW and pooled.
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
    _PARALLEL_HAND_CORR_TYPES,
    check_table_multiused,
    iter_ddid_chunks,
    open_ro_table,
    read_ddid_corr_types,
    read_ddid_to_spw_map,
    resolve_ant_ids_by_names,
    resolve_field_ids_by_names,
    target_parallel_hand_retention,
)
from radio_bench.grading.schema import (
    ExtractConfig,
    ObservableRecord,
    ObservableStatusLiteral,
    finite_observable,
)

POSTCAL_OBSERVABLE_KEYS: tuple[tuple[str, str | None], ...] = (
    ("postcal.chan_diff_std_over_mad", None),
    ("postcal.chan_diff_std_over_mad_per_spw", None),
    ("postcal.chan_diff_gt10sigma_frac", None),
    ("postcal.chan_diff_gt10sigma_frac_per_spw", None),
    ("postcal.strong_frac", None),
    ("postcal.mild_frac", None),
    ("postcal.retention", None),
    ("postcal.flag_delta_frac", None),
)

_RESERVOIR_K = 200_000
_AMP_RESERVOIR_K = 4096
_FLAG_VERSION_RE = re.compile(r"^flags\.before_rflag(?:_(\d+))?$")


class ChanDiffTracker:
    """Exact running std + bounded uniform reservoir for `|V(ch) - V(ch-1)| / sqrt(2)`.

    Ported (not imported) from radio-analyst `ms_inspect/tools/spw_amp_severity.py`
    (`_ChanDiffTracker`): adjacent-channel differencing cancels smooth sky and bandpass
    structure, leaving thermal noise (`std / (1.4826 MAD) ~ 1`) plus narrow-band or bursty RFI.
    The exact Chan parallel-variance update keeps rare bursts in `std`; the reservoir gives
    the median and MAD.
    """

    __slots__ = ("vals", "keys", "n_pairs", "mean", "m2", "_k")

    def __init__(self, k: int = _RESERVOIR_K) -> None:
        self._k = k
        self.vals = np.empty(0, dtype=np.float64)
        self.keys = np.empty(0, dtype=np.float64)
        self.n_pairs = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, dv_abs: np.ndarray, rng: np.random.Generator) -> None:
        m = int(dv_abs.size)
        if m == 0:
            return
        b_mean = float(np.mean(dv_abs))
        b_m2 = float(np.sum((dv_abs - b_mean) ** 2))
        if self.n_pairs == 0:
            self.mean = b_mean
            self.m2 = b_m2
        else:
            delta = b_mean - self.mean
            n_tot = self.n_pairs + m
            self.mean += delta * (m / n_tot)
            self.m2 += b_m2 + delta * delta * (self.n_pairs * m / n_tot)
        self.n_pairs += m
        vals = np.concatenate([self.vals, dv_abs])
        keys = np.concatenate([self.keys, rng.random(m)])
        if vals.size > self._k:
            keep = np.argpartition(keys, self._k)[: self._k]
            vals, keys = vals[keep], keys[keep]
        self.vals, self.keys = vals, keys

    def stats(self) -> tuple[float | None, float | None]:
        """`(std / (1.4826 MAD), fraction of reservoir above median + 10 * 1.4826 MAD)`."""
        if self.n_pairs == 0 or self.vals.size == 0:
            return None, None
        std = math.sqrt(max(0.0, self.m2 / self.n_pairs))
        med = float(np.median(self.vals))
        mad_sig = 1.4826 * float(np.median(np.abs(self.vals - med)))
        if mad_sig <= 0.0:
            return None, 0.0
        return std / mad_sig, float(np.mean(self.vals > (med + 10.0 * mad_sig)))


def _par_idx(corr: list[int]) -> list[int]:
    return [i for i, c in enumerate(corr) if c in _PARALLEL_HAND_CORR_TYPES]


def measure_chan_diff_and_amp_outliers(
    ms_path: Path, field_ids: list[int], *, chunk_size: int = 20_000, seed: int = 20261126
) -> dict[str, Any]:
    """Channel-difference statistic (per SPW and pooled) and strong/mild amplitude fractions.

    Strong/mild follow the 24A-376 builder convention (`datasets/vla_24a376_lband`): per
    field, SPW and channel, `|0.5 (|V_p0| + |V_p1|) - median| >= 8` (strong) or `>= 3.5`
    (mild) times `1.4826 MAD`, as a fraction of unflagged parallel-hand cells. The median and
    MAD come from a bounded per-channel reservoir (first pass); counts are exact (second pass).
    """
    ddid_spw = read_ddid_to_spw_map(ms_path)
    ddid_corr = read_ddid_corr_types(ms_path)
    rng = np.random.default_rng(seed)
    pooled = ChanDiffTracker()
    per_spw: dict[int, ChanDiffTracker] = {}
    fid_list = ",".join(str(int(f)) for f in field_ids)
    q = f"FIELD_ID IN [{fid_list}] && ANTENNA1 != ANTENNA2 && !FLAG_ROW"
    cols = ("CORRECTED_DATA", "FLAG", "FIELD_ID")

    def _par_amp(chunk: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        p_idx = _par_idx(ddid_corr.get(chunk.ddid, []))
        if not p_idx:
            return None
        vis = chunk.columns["CORRECTED_DATA"][p_idx]
        flg = chunk.columns["FLAG"][p_idx].astype(bool)
        return vis, flg, chunk.columns["FIELD_ID"].astype(np.int64)

    # Pass 1: channel differences + per (field, ddid, channel) amplitude reservoirs
    reservoirs: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    with open_ro_table(ms_path) as tb:
        if "CORRECTED_DATA" not in tb.colnames():
            raise KeyError("CORRECTED_DATA column missing")
        for chunk in iter_ddid_chunks(tb, cols, query_expr=q, chunk_size=chunk_size):
            res = _par_amp(chunk)
            if res is None:
                continue
            vis, flg, fids = res
            spw = ddid_spw.get(chunk.ddid, chunk.ddid)
            if vis.shape[1] >= 2:
                amp = np.abs(vis)
                pair = (
                    (~flg[:, 1:, :])
                    & (~flg[:, :-1, :])
                    & (amp[:, 1:, :] > 0)
                    & (amp[:, :-1, :] > 0)
                )
                if np.any(pair):
                    dv = np.abs(vis[:, 1:, :] - vis[:, :-1, :])[pair].astype(
                        np.float64
                    ) / math.sqrt(2.0)
                    pooled.add(dv, rng)
                    per_spw.setdefault(spw, ChanDiffTracker()).add(dv, rng)
            par_amp = 0.5 * (np.abs(vis[0]) + np.abs(vis[-1]))
            valid = ~np.any(flg, axis=0)
            for fid in np.unique(fids):
                rsel = fids == fid
                key = (int(fid), chunk.ddid)
                empty = (np.empty(0), np.empty(0))
                bank = reservoirs.setdefault(key, [empty] * par_amp.shape[0])
                for ch in range(par_amp.shape[0]):
                    v = par_amp[ch, rsel][valid[ch, rsel]]
                    if v.size == 0:
                        continue
                    vals = np.concatenate([bank[ch][0], v.astype(np.float64)])
                    keys = np.concatenate([bank[ch][1], rng.random(v.size)])
                    if vals.size > _AMP_RESERVOIR_K:
                        keep = np.argpartition(keys, _AMP_RESERVOIR_K)[:_AMP_RESERVOIR_K]
                        vals, keys = vals[keep], keys[keep]
                    bank[ch] = (vals, keys)

        centers: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for key, bank in reservoirs.items():
            med = np.full(len(bank), np.nan)
            mad = np.full(len(bank), np.nan)
            for ch, (b, _k) in enumerate(bank):
                if b.size >= 16:
                    med[ch] = float(np.median(b))
                    mad[ch] = 1.4826 * float(np.median(np.abs(b - med[ch])))
            centers[key] = (med, mad)

        # Pass 2: exact strong/mild counts against the pass-1 per-channel centers
        n_valid = 0
        n_strong = 0
        n_mild = 0
        for chunk in iter_ddid_chunks(tb, cols, query_expr=q, chunk_size=chunk_size):
            res = _par_amp(chunk)
            if res is None:
                continue
            vis, flg, fids = res
            par_amp = 0.5 * (np.abs(vis[0]) + np.abs(vis[-1]))
            valid = ~np.any(flg, axis=0)
            for fid in np.unique(fids):
                key = (int(fid), chunk.ddid)
                if key not in centers:
                    continue
                med, mad = centers[key]
                rsel = fids == fid
                ok_ch = np.isfinite(med) & np.isfinite(mad) & (mad > 0.0)
                v_ok = valid[:, rsel] & ok_ch[:, None]
                dev = np.abs(par_amp[:, rsel] - med[:, None])
                with np.errstate(invalid="ignore"):
                    n_strong += int(np.sum(v_ok & (dev >= 8.0 * mad[:, None])))
                    n_mild += int(np.sum(v_ok & (dev >= 3.5 * mad[:, None])))
                n_valid += int(np.sum(v_ok))

    p_ratio, p_gt10 = pooled.stats()
    out: dict[str, Any] = {
        "chan_diff_std_over_mad": p_ratio,
        "chan_diff_gt10sigma_frac": p_gt10,
        "chan_diff_std_over_mad_per_spw": {},
        "chan_diff_gt10sigma_frac_per_spw": {},
        "strong_frac": (n_strong / n_valid) if n_valid > 0 else None,
        "mild_frac": (n_mild / n_valid) if n_valid > 0 else None,
    }
    for spw, tr in sorted(per_spw.items()):
        r, g = tr.stats()
        if r is not None:
            out["chan_diff_std_over_mad_per_spw"][str(spw)] = r
        if g is not None:
            out["chan_diff_gt10sigma_frac_per_spw"][str(spw)] = g
    return out


def find_before_rflag_version(ms_path: Path) -> Path | None:
    """Earliest `before_rflag[_N]` flag version saved by radio-analyst `ms_apply_rflag`."""
    fv = Path(str(ms_path).rstrip("/") + ".flagversions")
    if not fv.is_dir():
        return None
    cands: list[tuple[int, Path]] = []
    for p in fv.iterdir():
        m = _FLAG_VERSION_RE.match(p.name)
        if m and (p / "table.dat").is_file():
            cands.append((int(m.group(1)) if m.group(1) else 1, p))
    return min(cands, key=lambda t: t[0])[1] if cands else None


def flag_delta_fraction(
    ms_path: Path,
    version_path: Path,
    field_ids: list[int],
    *,
    exclude_ant_ids: list[int] | None = None,
) -> float | None:
    """Cells flagged now but not in `version_path`, over all target parallel-hand cells."""
    import casatools

    with open_ro_table(version_path) as tv:
        if int(tv.nrows()) == 0:
            return None
    newly = 0
    total = 0
    with open_ro_table(ms_path) as tb:
        fids = np.asarray(tb.getcol("FIELD_ID"), dtype=np.int64)
        a1 = np.asarray(tb.getcol("ANTENNA1"), dtype=np.int64)
        a2 = np.asarray(tb.getcol("ANTENNA2"), dtype=np.int64)
        tgt = np.isin(fids, field_ids) & (a1 != a2)
        if exclude_ant_ids:
            tgt &= ~np.isin(a1, exclude_ant_ids) & ~np.isin(a2, exclude_ant_ids)
        n_main = int(tb.nrows())
        tv = casatools.table()
        opened = False
        try:
            opened = bool(
                tv.open(str(version_path), nomodify=True, lockoptions={"option": "usernoread"})
            )
            if int(tv.nrows()) != n_main:
                raise ValueError(
                    f"Flag version {version_path.name} has {tv.nrows()} rows, MS has {n_main}"
                )
            for chunk in iter_ddid_chunks(tb, ("FLAG", "FLAG_ROW"), include_rownumbers=True):
                rows = chunk.rownumbers
                sel = tgt[rows]
                if not np.any(sel):
                    continue
                sub = tv.selectrows([int(r) for r in rows[sel]])
                try:
                    old_flag = np.asarray(sub.getcol("FLAG"), dtype=bool)
                    old_row = np.asarray(sub.getcol("FLAG_ROW"), dtype=bool)
                finally:
                    with contextlib.suppress(Exception):
                        sub.close()
                    with contextlib.suppress(Exception):
                        sub.done()
                flg = chunk.columns["FLAG"].astype(bool)
                p_idx = [0, flg.shape[0] - 1] if flg.shape[0] >= 2 else [0]
                now = (
                    flg[p_idx][:, :, sel]
                    | chunk.columns["FLAG_ROW"].astype(bool)[sel][None, None, :]
                )
                before = old_flag[p_idx] | old_row[None, None, :]
                newly += int(np.sum(now & ~before))
                total += int(now.size)
        finally:
            if opened:
                with contextlib.suppress(Exception):
                    tv.close()
            with contextlib.suppress(Exception):
                tv.done()
    return float(newly / total) if total > 0 else None


def extract_postcal(
    workspace_dir: Path,
    extract_config: ExtractConfig,
    ref_arrays_dir: Path | None = None,
    *,
    table_locked: bool = False,
) -> tuple[dict[str, ObservableRecord], list[str]]:
    """Extract raw post-calibration target RFI observables from `/workspace/input.ms`."""
    ws = Path(workspace_dir)
    input_ms = ws / "input.ms"
    errors: list[str] = []
    obs: dict[str, ObservableRecord] = {}

    def _fill(
        status: ObservableStatusLiteral, prov: str
    ) -> tuple[dict[str, ObservableRecord], list[str]]:
        for key, unit in POSTCAL_OBSERVABLE_KEYS:
            obs[key] = ObservableRecord(value=None, status=status, unit=unit, provenance=prov)
        return obs, errors

    if not (input_ms / "table.dat").is_file():
        errors.append("Missing /workspace/input.ms")
        return _fill("missing_artifact", "input.ms")
    if table_locked or check_table_multiused(input_ms):
        return _fill("locked_or_unreadable", "input.ms")

    target_names = extract_config.roles.target_fields
    tgt_fids = resolve_field_ids_by_names(input_ms, target_names)
    if not tgt_fids:
        errors.append(f"No target fields {target_names} found in input.ms")
        return _fill("not_applicable", "input.ms")
    dead_ids = (
        resolve_ant_ids_by_names(input_ms, list(extract_config.roles.dead_antennas))
        if extract_config.target_retention_excludes_dead_antenna
        else []
    )
    prov = "input.ms::CORRECTED_DATA[target]"

    try:
        m = measure_chan_diff_and_amp_outliers(input_ms, tgt_fids)
        obs["postcal.chan_diff_std_over_mad"] = finite_observable(
            m["chan_diff_std_over_mad"],
            provenance=prov,
            missing_status="extractor_error",
            ndigits=6,
        )
        obs["postcal.chan_diff_gt10sigma_frac"] = finite_observable(
            m["chan_diff_gt10sigma_frac"], provenance=prov, missing_status="extractor_error"
        )
        for key in ("chan_diff_std_over_mad_per_spw", "chan_diff_gt10sigma_frac_per_spw"):
            obs[f"postcal.{key}"] = ObservableRecord(
                value=m[key] or None,
                status="measured" if m[key] else "extractor_error",
                provenance=prov,
            )
        for key in ("strong_frac", "mild_frac"):
            obs[f"postcal.{key}"] = finite_observable(
                m[key], provenance=prov, missing_status="extractor_error"
            )
    except Exception as exc:
        errors.append(f"Channel-difference statistic failed: {type(exc).__name__}: {exc}")
        for key, unit in POSTCAL_OBSERVABLE_KEYS[:6]:
            obs[key] = ObservableRecord(value=None, status="extractor_error", unit=unit)

    try:
        ret = target_parallel_hand_retention(input_ms, tgt_fids, exclude_ant_ids=dead_ids)
        obs["postcal.retention"] = finite_observable(
            ret, provenance="input.ms::FLAG[target]", missing_status="extractor_error", ndigits=6
        )
    except Exception as exc:
        errors.append(f"Retention failed: {type(exc).__name__}: {exc}")
        obs["postcal.retention"] = ObservableRecord(value=None, status="extractor_error")

    ver = find_before_rflag_version(input_ms)
    if ver is None:
        obs["postcal.flag_delta_frac"] = ObservableRecord(
            value=None, status="not_applicable", provenance="input.ms.flagversions"
        )
    else:
        try:
            delta = flag_delta_fraction(input_ms, ver, tgt_fids, exclude_ant_ids=dead_ids)
            obs["postcal.flag_delta_frac"] = finite_observable(
                delta,
                provenance=f"input.ms::FLAG vs {ver.name}",
                missing_status="extractor_error",
                ndigits=6,
            )
        except Exception as exc:
            errors.append(f"Flag delta vs {ver.name} failed: {type(exc).__name__}: {exc}")
            obs["postcal.flag_delta_frac"] = ObservableRecord(value=None, status="extractor_error")
    return obs, errors
