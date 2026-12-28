"""Standalone CASA 6.7.6.14 full-Stokes IQUV end-to-end oracle solver for g_3c391_e2e."""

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
    (math.radians(202.784533), math.radians(30.509155)),
    (math.radians(24.422081), math.radians(33.159759)),
    (math.radians(85.650575), math.radians(49.852009)),
    (math.radians(80.291192), math.radians(16.639458)),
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
    import numpy as np

    with _open_table(ms_path / "FIELD", nomodify=True) as tb_f:
        field_names = [str(x) for x in tb_f.getcol("NAME")]
        phase_dir = tb_f.getcol("PHASE_DIR")

    with _open_table(ms_path / "ANTENNA", nomodify=True) as tb_a:
        ant_names = [str(x) for x in tb_a.getcol("NAME")]
        ant_pos = tb_a.getcol("POSITION")

    with _open_table(ms_path / "SPECTRAL_WINDOW", nomodify=True) as tb_s:
        nchan = int(len(tb_s.getcol("CHAN_FREQ")[:, 0]))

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

    target_fids = [
        i
        for i in range(nfields)
        if any(
            i != j and _ang_sep_rad(ras[i], decs[i], ras[j], decs[j]) < math.radians(1.0)
            for j in range(nfields)
        )
    ]
    non_target = [i for i in range(nfields) if i not in target_fids]
    flux_fid = min(
        non_target,
        key=lambda i: min(
            _ang_sep_rad(ras[i], decs[i], kra, kdec) for kra, kdec in _KNOWN_VLA_FLUX_CALS_RAD
        ),
    )
    remaining = [i for i in non_target if i != flux_fid]
    xs = [math.cos(decs[i]) * math.cos(ras[i]) for i in target_fids]
    ys = [math.cos(decs[i]) * math.sin(ras[i]) for i in target_fids]
    zs = [math.sin(decs[i]) for i in target_fids]
    mean_ra = math.atan2(float(np.mean(ys)), float(np.mean(xs))) % (2.0 * math.pi)
    mean_dec = math.asin(
        max(
            -1.0,
            min(
                1.0,
                float(np.mean(zs))
                / math.hypot(
                    math.hypot(float(np.mean(xs)), float(np.mean(ys))), float(np.mean(zs))
                ),
            ),
        )
    )
    phasecenter = f"J2000 {math.degrees(mean_ra):.8f}deg {math.degrees(mean_dec):.8f}deg"

    t_ra = float(np.mean([ras[i] for i in target_fids]))
    t_dec = float(np.mean([decs[i] for i in target_fids]))
    phase_fid = min(remaining, key=lambda i: _ang_sep_rad(ras[i], decs[i], t_ra, t_dec))
    aux_fids = [i for i in remaining if i != phase_fid]

    scan1_mask = scans == 1
    scan1_is_short = (
        float(np.max(times[scan1_mask]) - np.min(times[scan1_mask])) < 45.0
        if np.any(scan1_mask)
        else False
    )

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
            c0, c1 = max(0, nchan // 8), max(1, nchan - nchan // 8)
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
    good_ants = [i for i in range(len(ant_names)) if i not in set(dead_ids) | set(bad_ids)]
    center = np.median(ant_pos[:, good_ants], axis=1)
    refant_id = min(good_ants, key=lambda i: float(np.linalg.norm(ant_pos[:, i] - center)))

    return {
        "field_names": field_names,
        "ant_names": ant_names,
        "flux_fid": flux_fid,
        "phase_fid": phase_fid,
        "aux_fids": aux_fids,
        "target_fids": target_fids,
        "flux_cal": field_names[flux_fid],
        "phase_cal": field_names[phase_fid],
        "leak_cal": field_names[aux_fids[0]] if aux_fids else "",
        "dead_antennas": sorted({ant_names[i] for i in dead_ids} | {ant_names[i] for i in bad_ids}),
        "scan1_is_short": scan1_is_short,
        "refant": ant_names[refant_id],
        "nchan": nchan,
        "phasecenter": phasecenter,
    }


def _flag_postcal_bad_antennas(ms_path: Path, flux_fid: int, ant_names: list[str]) -> list[str]:
    """Flag antennas with high complex residual RMS in calibrated flux-calibrator visibilities."""
    import numpy as np
    from casatasks import flagdata

    with _open_table(ms_path, nomodify=True) as tb_m:
        q = tb_m.query(f"FIELD_ID == {flux_fid} && ANTENNA1 != ANTENNA2 && !FLAG_ROW")
        try:
            a1 = q.getcol("ANTENNA1")
            a2 = q.getcol("ANTENNA2")
            d = q.getcol("CORRECTED_DATA")
            fl = q.getcol("FLAG")
        finally:
            q.close()

    nch = d.shape[1]
    c0, c1 = max(0, nch // 8), max(1, nch - nch // 8)
    vis = d[[0, -1], c0:c1, :]
    good = ~fl[[0, -1], c0:c1, :]
    all_good = vis[good]
    if all_good.size < 100:
        return []
    ref_mean = complex(np.mean(all_good))
    ref_abs = abs(ref_mean)
    if ref_abs <= 0.0:
        return []

    rel_rms: dict[int, float] = {}
    for aid in range(len(ant_names)):
        row_mask = (a1 == aid) | (a2 == aid)
        if not np.any(row_mask):
            continue
        v_a = vis[:, :, row_mask]
        g_a = good[:, :, row_mask]
        vals = v_a[g_a]
        if vals.size < 50:
            continue
        rel_rms[aid] = float(np.sqrt(np.mean(np.abs(vals - ref_mean) ** 2)) / ref_abs)

    if not rel_rms:
        return []
    med_rms = float(np.median(list(rel_rms.values())))
    thresh = max(0.05, 2.5 * med_rms)
    flagged = sorted(ant_names[aid] for aid, val in rel_rms.items() if val > thresh)
    if flagged:
        flagdata(
            vis=str(ms_path),
            mode="manual",
            antenna=",".join(flagged),
            flagbackup=False,
        )
    return flagged


def run_solver(workspace: Path) -> None:
    from casatasks import (
        applycal,
        bandpass,
        flagdata,
        fluxscale,
        gaincal,
        polcal,
        setjy,
        split,
        statwt,
        tclean,
    )

    ms_path = workspace / "input.ms"
    ms_str = str(ms_path)
    info = _inspect_ms(ms_path)

    flux_cal = info["flux_cal"]
    phase_cal = info["phase_cal"]
    leak_cal = info["leak_cal"]
    refant = info["refant"]
    target_sel = f"{min(info['target_fids'])}~{max(info['target_fids'])}"

    nchan = info["nchan"]
    edge = max(1, min(5, nchan // 12))
    inner_spw = f"0:{edge}~{nchan - 1 - edge}"
    mid_lo = max(0, nchan // 2 - 5)
    mid_hi = min(nchan - 1, mid_lo + 9)
    center_spw = f"0:{mid_lo}~{mid_hi}"

    # 1. Pre-calibration flagging & flux model.
    if info["scan1_is_short"]:
        flagdata(vis=ms_str, mode="manual", scan="1", flagbackup=False)
    if info["dead_antennas"]:
        flagdata(
            vis=ms_str, mode="manual", antenna=",".join(info["dead_antennas"]), flagbackup=False
        )
    flagdata(vis=ms_str, mode="quack", quackinterval=10.0, quackmode="beg", flagbackup=False)
    setjy(
        vis=ms_str,
        field=flux_cal,
        standard="Perley-Butler 2017",
        model="3C286_C.im",
        usescratch=True,
        scalebychan=True,
        spw="",
    )

    def _tbl(suffix: str) -> str:
        p = workspace / f"cal.{suffix}"
        shutil.rmtree(p, ignore_errors=True)
        return str(p)

    def _solve_all_caltables() -> list[str]:
        g0 = _tbl("G0")
        gaincal(
            vis=ms_str,
            caltable=g0,
            field=flux_cal,
            refant=refant,
            spw=center_spw,
            calmode="p",
            solint="int",
            minsnr=5.0,
        )
        k0 = _tbl("K0")
        gaincal(
            vis=ms_str,
            caltable=k0,
            field=flux_cal,
            refant=refant,
            spw=inner_spw,
            gaintype="K",
            solint="inf",
            combine="scan",
            minsnr=5.0,
            gaintable=[g0],
        )
        b0 = _tbl("B0")
        bandpass(
            vis=ms_str,
            caltable=b0,
            field=flux_cal,
            spw="",
            refant=refant,
            combine="scan",
            solint="inf",
            bandtype="B",
            gaintable=[g0, k0],
        )
        g1 = _tbl("G1")
        gaincal(
            vis=ms_str,
            caltable=g1,
            field=flux_cal,
            spw=inner_spw,
            solint="inf",
            refant=refant,
            gaintype="G",
            calmode="ap",
            solnorm=False,
            gaintable=[k0, b0],
            interp=["linear", "nearest"],
        )
        gaincal(
            vis=ms_str,
            caltable=g1,
            field=phase_cal,
            spw=inner_spw,
            solint="inf",
            refant=refant,
            gaintype="G",
            calmode="ap",
            gaintable=[k0, b0],
            append=True,
        )
        if leak_cal:
            gaincal(
                vis=ms_str,
                caltable=g1,
                field=leak_cal,
                spw=inner_spw,
                solint="inf",
                refant=refant,
                gaintype="G",
                calmode="ap",
                gaintable=[k0, b0],
                append=True,
            )

        alpha = math.log(7.53174 / 7.6686) / math.log(4665.0 / 4536.0)
        setjy(
            vis=ms_str,
            field=flux_cal,
            standard="manual",
            spw="0",
            fluxdensity=[7.6686, 0.0, 0.0, 0.0],
            spix=[alpha, 0.0],
            reffreq="4536.0MHz",
            polindex=[0.112, 0.0],
            polangle=[33.0 * math.pi / 180.0, 0.0],
            scalebychan=True,
            usescratch=False,
        )
        kcross = _tbl("Kcross")
        gaincal(
            vis=ms_str,
            caltable=kcross,
            field=flux_cal,
            spw=inner_spw,
            gaintype="KCROSS",
            solint="inf",
            combine="scan",
            refant=refant,
            gaintable=[k0, b0, g1],
            gainfield=["", "", flux_cal],
            parang=True,
        )
        d2 = _tbl("D2")
        polcal(
            vis=ms_str,
            caltable=d2,
            field=phase_cal,
            spw=inner_spw,
            refant=refant,
            poltype="Df+QU",
            solint="inf",
            combine="scan",
            gaintable=[k0, b0, g1, kcross],
            gainfield=["", "", phase_cal, ""],
        )
        x1 = _tbl("X1")
        polcal(
            vis=ms_str,
            caltable=x1,
            field=flux_cal,
            combine="scan",
            refant=refant,
            poltype="Xf",
            solint="inf",
            gaintable=[k0, b0, g1, kcross, d2],
            gainfield=["", "", flux_cal, "", ""],
        )
        fscale = _tbl("fluxscale1")
        transfers = [phase_cal] + ([leak_cal] if leak_cal else [])
        fluxscale(
            vis=ms_str,
            caltable=g1,
            fluxtable=fscale,
            reference=[flux_cal],
            transfer=transfers,
            incremental=False,
        )
        return [fscale, k0, b0, kcross, d2, x1]

    # 2. Delay, bandpass, complex gain, polarization calibration + post-cal bad-antenna check.
    all_tables = _solve_all_caltables()
    applycal(
        vis=ms_str,
        field=flux_cal,
        gaintable=all_tables,
        gainfield=[flux_cal, "", "", "", "", ""],
        interp=["nearest", "", "", "", "", ""],
        calwt=[False],
        parang=True,
        flagbackup=False,
    )
    bad_ants = _flag_postcal_bad_antennas(ms_path, info["flux_fid"], info["ant_names"])
    if bad_ants:
        all_tables = _solve_all_caltables()

    # 3. Final full-Stokes applycal across all calibrators and target fields.
    for cal_field in [flux_cal, leak_cal, phase_cal]:
        if not cal_field:
            continue
        applycal(
            vis=ms_str,
            field=cal_field,
            gaintable=all_tables,
            gainfield=[cal_field, "", "", "", "", ""],
            interp=["nearest", "", "", "", "", ""],
            calwt=[False],
            parang=True,
            flagbackup=False,
        )
    applycal(
        vis=ms_str,
        field=target_sel,
        gaintable=all_tables,
        gainfield=[phase_cal, "", "", "", "", ""],
        interp=["linear", "", "", "", "", ""],
        calwt=[False],
        parang=True,
        flagbackup=False,
    )

    # 4. Split calibrated targets, statwt, and full-Stokes IQUV multiscale mosaic clean.
    split_ms = workspace / "targets_calibrated.ms"
    shutil.rmtree(split_ms, ignore_errors=True)
    split(vis=ms_str, outputvis=str(split_ms), datacolumn="corrected", field=target_sel)
    statwt(vis=str(split_ms), datacolumn="data")

    imagename = str(workspace / "mosaic_target")
    for suffix in (".image", ".pb", ".psf", ".residual", ".model", ".mask", ".sumwt", ".weight"):
        shutil.rmtree(imagename + suffix, ignore_errors=True)

    common_kw: dict[str, Any] = dict(
        vis=str(split_ms),
        imagename=imagename,
        field="",
        spw="",
        specmode="mfs",
        gridder="mosaic",
        deconvolver="multiscale",
        smallscalebias=0.9,
        imsize=[480, 480],
        cell=["2.5arcsec", "2.5arcsec"],
        phasecenter=info["phasecenter"],
        stokes="IQUV",
        weighting="briggs",
        robust=0.5,
        pblimit=0.2,
        pbcor=False,
        datacolumn="data",
        gain=0.1,
        usemask="auto-multithresh",
        pbmask=0.2,
        sidelobethreshold=1.5,
        noisethreshold=4.25,
        lownoisethreshold=1.5,
        negativethreshold=0.0,
        minbeamfrac=0.3,
        growiterations=50,
        dogrowprune=False,
        interactive=False,
        savemodel="none",
    )
    tclean(
        scales=[0, 6, 18, 54],
        niter=12000,
        cycleniter=2500,
        nmajor=8,
        threshold="1.5mJy",
        restart=False,
        **common_kw,
    )
    tclean(
        scales=[0, 6, 18],
        niter=25000,
        cycleniter=4500,
        nmajor=12,
        threshold="1.0mJy",
        restart=True,
        calcres=False,
        calcpsf=False,
        **common_kw,
    )

    _verify_unlocked(ms_path)
    _verify_unlocked(workspace / "mosaic_target.image")
    _verify_unlocked(workspace / "mosaic_target.pb")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone CASA full-Stokes IQUV oracle solver for g_3c391_e2e."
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
