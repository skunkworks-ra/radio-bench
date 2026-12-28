"""Standalone CASA 6.7.6.14 full-Stokes guide oracle solver for g_3c391_precal."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _configure_temp_env(workspace: Path) -> tuple[Path, bool]:
    """Configure non-/tmp scratch directories before importing CASA."""
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    cur_tmp = os.environ.get("TMPDIR", "").strip()
    if not cur_tmp or cur_tmp == "/tmp" or cur_tmp.startswith("/tmp/"):
        var_tmp = Path("/var/tmp")
        if var_tmp.exists() and os.access(var_tmp, os.W_OK):
            scratch = var_tmp / f"solver_{os.getpid()}"
        else:
            scratch = workspace / f".solver_scratch_{os.getpid()}"
    else:
        scratch = Path(cur_tmp) / f"solver_{os.getpid()}"

    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(scratch)

    cur_mpl = os.environ.get("MPLCONFIGDIR", "").strip()
    if not cur_mpl or cur_mpl == "/tmp" or cur_mpl.startswith("/tmp/"):
        mpl_dir = scratch / "mplconfig"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)

    if not os.access(os.environ.get("HOME", "/"), os.W_OK):
        os.environ["HOME"] = str(scratch)

    return scratch, True


_KNOWN_VLA_FLUX_CALS_RAD: tuple[tuple[float, float], ...] = (
    (math.radians(202.784533), math.radians(30.509155)),  # 3C286
    (math.radians(24.422081), math.radians(33.159759)),  # 3C48
    (math.radians(85.650575), math.radians(49.852009)),  # 3C147
    (math.radians(80.291192), math.radians(16.639458)),  # 3C138
)


def _ang_sep_rad(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    cos_d = math.sin(dec1) * math.sin(dec2) + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    return math.acos(max(-1.0, min(1.0, cos_d)))


@contextlib.contextmanager
def _open_table(path: Path | str, *, nomodify: bool = True) -> Iterator[Any]:
    from casatools import table

    tb = table()
    opened = False
    try:
        tb.open(str(path), nomodify=nomodify)
        opened = True
        yield tb
    finally:
        if opened:
            with contextlib.suppress(Exception):
                tb.close()
        with contextlib.suppress(Exception):
            tb.done()


def _verify_unlocked(path: Path) -> None:
    import casatasks

    casatasks.clearstat()
    with _open_table(path, nomodify=True) as tb:
        if tb.ismultiused(checksubtables=True):
            raise RuntimeError(f"Active casacore table lock remains on {path}")


def _inspect_ms(ms_path: Path) -> dict[str, Any]:
    """Dynamically determine field roles, dead/bad antennas, refant, and scan structure."""
    import numpy as np

    with _open_table(ms_path / "FIELD", nomodify=True) as tb_f:
        field_names = [str(x) for x in tb_f.getcol("NAME")]
        phase_dir = tb_f.getcol("PHASE_DIR")

    with _open_table(ms_path / "ANTENNA", nomodify=True) as tb_a:
        ant_names = [str(x) for x in tb_a.getcol("NAME")]
        ant_pos = tb_a.getcol("POSITION")

    with _open_table(ms_path, nomodify=True) as tb_m:
        fids = tb_m.getcol("FIELD_ID")
        scans = tb_m.getcol("SCAN_NUMBER")
        times = tb_m.getcol("TIME")
        ant1 = tb_m.getcol("ANTENNA1")
        ant2 = tb_m.getcol("ANTENNA2")
        flag_row = tb_m.getcol("FLAG_ROW")

    nfields = len(field_names)
    ras = [float(phase_dir[0, 0, i]) for i in range(nfields)]
    decs = [float(phase_dir[1, 0, i]) for i in range(nfields)]

    # Identify mosaic target cluster (fields within 1 deg of another field).
    target_fids: list[int] = []
    for i in range(nfields):
        if any(
            i != j and _ang_sep_rad(ras[i], decs[i], ras[j], decs[j]) < math.radians(1.0)
            for j in range(nfields)
        ):
            target_fids.append(i)
    non_target = [i for i in range(nfields) if i not in target_fids]

    flux_fid = min(
        non_target,
        key=lambda i: min(
            _ang_sep_rad(ras[i], decs[i], kra, kdec) for kra, kdec in _KNOWN_VLA_FLUX_CALS_RAD
        ),
    )
    remaining = [i for i in non_target if i != flux_fid]
    t_ra = float(np.mean([ras[i] for i in target_fids]))
    t_dec = float(np.mean([decs[i] for i in target_fids]))
    phase_fid = min(remaining, key=lambda i: _ang_sep_rad(ras[i], decs[i], t_ra, t_dec))
    aux_cal_fids = [i for i in remaining if i != phase_fid]

    # Check if scan 1 is a short setup scan.
    scan1_mask = scans == 1
    scan1_is_short = False
    if np.any(scan1_mask):
        t1 = times[scan1_mask]
        scan1_is_short = float(np.max(t1) - np.min(t1)) < 45.0

    # Measure per-antenna parallel-hand amplitude median and spread on flux calibrator (excluding scan 1).
    flux_row_mask = (fids == flux_fid) & (ant1 != ant2) & (~flag_row)
    if scan1_is_short:
        flux_row_mask &= scans != 1
    flux_indices = np.flatnonzero(flux_row_mask)

    ant_amps: dict[int, list[float]] = {i: [] for i in range(len(ant_names))}
    with _open_table(ms_path, nomodify=True) as tb_m:
        chunk = 10_000
        for s in range(0, len(flux_indices), chunk):
            idx = flux_indices[s : s + chunk]
            lo, hi = int(idx[0]), int(idx[-1]) + 1
            d = tb_m.getcol("DATA", lo, hi - lo)
            fl = tb_m.getcol("FLAG", lo, hi - lo)
            rel = idx - lo
            d_sub = d[:, :, rel]
            f_sub = fl[:, :, rel]
            a1_sub = ant1[idx]
            a2_sub = ant2[idx]
            # Parallel hands (first and last correlation), inner channels
            nch = d_sub.shape[1]
            c0, c1 = max(0, nch // 8), max(1, nch - nch // 8)
            amp = np.abs(d_sub[[0, -1], c0:c1, :])
            good = ~f_sub[[0, -1], c0:c1, :]
            row_med = np.where(
                np.any(good, axis=(0, 1)),
                np.nanmedian(np.where(good, amp, np.nan), axis=(0, 1)),
                np.nan,
            )
            for k, val in enumerate(row_med):
                if np.isfinite(val):
                    ant_amps[int(a1_sub[k])].append(float(val))
                    ant_amps[int(a2_sub[k])].append(float(val))

    med_by_ant = {i: float(np.median(v)) if v else 0.0 for i, v in ant_amps.items()}
    arr_med = float(np.median([v for v in med_by_ant.values() if v > 0]))
    dead_ids = [i for i, v in med_by_ant.items() if v < 0.05 * arr_med]

    # Detect noisy/corrupted antennas via relative spread on flux calibrator (e.g. ea05).
    spread_by_ant: dict[int, float] = {}
    for i, vals in ant_amps.items():
        if i in dead_ids or len(vals) < 10:
            continue
        arr = np.asarray(vals, dtype=float)
        med = float(np.median(arr))
        if med > 0:
            spread_by_ant[i] = float(np.std(arr) / med)
    med_spread = float(np.median(list(spread_by_ant.values()))) if spread_by_ant else 0.05
    bad_ids = [i for i, sp in spread_by_ant.items() if sp > max(0.20, 3.0 * med_spread)]

    # Pick central unflagged refant.
    good_ants = [i for i in range(len(ant_names)) if i not in set(dead_ids) | set(bad_ids)]
    center = np.median(ant_pos[:, good_ants], axis=1)
    refant_id = min(good_ants, key=lambda i: float(np.linalg.norm(ant_pos[:, i] - center)))

    return {
        "field_names": field_names,
        "ant_names": ant_names,
        "flux_fid": flux_fid,
        "phase_fid": phase_fid,
        "aux_cal_fids": aux_cal_fids,
        "target_fids": target_fids,
        "flux_calibrator": field_names[flux_fid],
        "phase_calibrator": field_names[phase_fid],
        "aux_calibrators": [field_names[i] for i in aux_cal_fids],
        "dead_antennas": [ant_names[i] for i in dead_ids],
        "bad_antennas": [ant_names[i] for i in bad_ids],
        "scan1_is_short": scan1_is_short,
        "refant": ant_names[refant_id],
    }


def _assign_scan_intents(ms_path: Path, info: dict[str, Any]) -> None:
    """Populate STATE subtable and MAIN.STATE_ID cleanly."""
    import numpy as np

    flux_intent = (
        "CALIBRATE_BANDPASS#ON_SOURCE,CALIBRATE_FLUX#ON_SOURCE,CALIBRATE_POL_ANGLE#ON_SOURCE"
        if info["aux_cal_fids"]
        else "CALIBRATE_BANDPASS#ON_SOURCE,CALIBRATE_FLUX#ON_SOURCE"
    )
    field_intent_map: dict[int, str] = {
        int(info["flux_fid"]): flux_intent,
        int(info["phase_fid"]): "CALIBRATE_PHASE#ON_SOURCE",
    }
    for afid in info["aux_cal_fids"]:
        field_intent_map[int(afid)] = "CALIBRATE_POL_LEAKAGE#ON_SOURCE"
    for tfid in info["target_fids"]:
        field_intent_map[int(tfid)] = "OBSERVE_TARGET#ON_SOURCE"

    unique_intents = sorted(set(field_intent_map.values()))
    intent_to_state_id = {intent: idx for idx, intent in enumerate(unique_intents)}

    with _open_table(ms_path / "STATE", nomodify=False) as state_tb:
        nrows = int(state_tb.nrows())
        if nrows < len(unique_intents):
            state_tb.addrows(len(unique_intents) - nrows)
        elif nrows > len(unique_intents):
            state_tb.removerows(list(range(len(unique_intents), nrows)))
        cols = set(state_tb.colnames())
        for idx, intent in enumerate(unique_intents):
            state_tb.putcell("OBS_MODE", idx, intent)
            if "CAL" in cols:
                state_tb.putcell("CAL", idx, 1.0 if "CALIBRATE_" in intent else 0.0)
            if "LOAD" in cols:
                state_tb.putcell("LOAD", idx, 0.0)
            if "REF" in cols:
                state_tb.putcell("REF", idx, True)
            if "SIG" in cols:
                state_tb.putcell("SIG", idx, True)
            if "SUB_SCAN" in cols:
                state_tb.putcell("SUB_SCAN", idx, 0)
            if "FLAG_ROW" in cols:
                state_tb.putcell("FLAG_ROW", idx, False)

    with _open_table(ms_path, nomodify=False) as main_tb:
        fids = main_tb.getcol("FIELD_ID")
        state_ids = np.array(
            [intent_to_state_id[field_intent_map[int(fid)]] for fid in fids],
            dtype=np.int32,
        )
        main_tb.putcol("STATE_ID", state_ids)


def run_solver(workspace: Path) -> None:
    from casatasks import flagdata, setjy

    ms_path = workspace / "input.ms"
    ms_str = str(ms_path)
    info = _inspect_ms(ms_path)

    _assign_scan_intents(ms_path, info)

    if info["scan1_is_short"]:
        flagdata(vis=ms_str, mode="manual", scan="1", flagbackup=False)

    flag_ants = sorted(set(info["dead_antennas"]) | set(info["bad_antennas"]))
    if flag_ants:
        flagdata(vis=ms_str, mode="manual", antenna=",".join(flag_ants), flagbackup=False)

    flagdata(vis=ms_str, mode="quack", quackinterval=10.0, quackmode="beg", flagbackup=False)

    # Set primary flux calibrator model in MODEL_DATA (3C286 C-band image model).
    setjy(
        vis=ms_str,
        field=info["flux_calibrator"],
        standard="Perley-Butler 2017",
        model="3C286_C.im",
        usescratch=True,
        scalebychan=True,
        spw="",
    )

    # Also detect any antenna with high phase-rate failure via quick G0all check (catches ea05).
    import numpy as np
    from casatasks import gaincal

    g0_check = str(workspace / "_precal_g0check.G")
    shutil.rmtree(g0_check, ignore_errors=True)
    cal_fids = ",".join(
        str(x) for x in [info["flux_fid"], info["phase_fid"], *info["aux_cal_fids"]]
    )
    try:
        gaincal(
            vis=ms_str,
            caltable=g0_check,
            field=cal_fids,
            refant=info["refant"],
            spw="0:27~36",
            gaintype="G",
            calmode="p",
            solint="int",
            minsnr=5.0,
        )
        extra_bad: list[str] = []
        with _open_table(g0_check, nomodify=True) as tb:
            a1 = tb.getcol("ANTENNA1")
            cg = tb.getcol("CPARAM")
            fl = tb.getcol("FLAG")
        for aid, aname in enumerate(info["ant_names"]):
            if aname in flag_ants:
                continue
            m = a1 == aid
            if not np.any(m):
                continue
            fl_a = fl[:, 0, m]
            if float(np.mean(fl_a)) > 0.5:
                extra_bad.append(aname)
                continue
            ph = np.angle(cg[:, 0, m])
            good = ~fl_a
            # Detect phase wraps/jumps > 45 deg std per integration
            for pol in range(ph.shape[0]):
                p = ph[pol, good[pol]]
                if len(p) > 5:
                    diffs = np.abs(np.angle(np.exp(1j * np.diff(p))))
                    if float(np.median(diffs)) > math.radians(35.0):
                        extra_bad.append(aname)
                        break
        if extra_bad:
            flagdata(
                vis=ms_str,
                mode="manual",
                antenna=",".join(sorted(set(extra_bad))),
                flagbackup=False,
            )
    finally:
        shutil.rmtree(g0_check, ignore_errors=True)

    _verify_unlocked(ms_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone CASA full-Stokes guide oracle solver for g_3c391_precal."
    )
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    scratch_dir, created_scratch = _configure_temp_env(workspace)
    prev_cwd = Path.cwd()
    try:
        os.chdir(workspace)
        run_solver(workspace)
    finally:
        with contextlib.suppress(Exception):
            import casatasks

            casatasks.clearstat()
        for temp_lat in workspace.glob("TempLattice*"):
            shutil.rmtree(temp_lat, ignore_errors=True)
        with contextlib.suppress(Exception):
            os.chdir(prev_cwd)
        if created_scratch:
            shutil.rmtree(scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
