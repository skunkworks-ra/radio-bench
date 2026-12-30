"""Standalone CASA 6.7.6.14 full-Stokes guide oracle solver for g_3c391_calibrate."""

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


def _inspect_roles_and_refant(ms_path: Path) -> dict[str, Any]:
    import numpy as np

    with _open_table(ms_path / "FIELD", nomodify=True) as tb_f:
        field_names = [str(x) for x in tb_f.getcol("NAME")]
        phase_dir = tb_f.getcol("PHASE_DIR")

    with _open_table(ms_path / "ANTENNA", nomodify=True) as tb_a:
        ant_names = [str(x) for x in tb_a.getcol("NAME")]
        ant_pos = tb_a.getcol("POSITION")

    with _open_table(ms_path / "SPECTRAL_WINDOW", nomodify=True) as tb_s:
        freqs = tb_s.getcol("CHAN_FREQ")[:, 0].astype(float)
        nchan = int(len(freqs))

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
    t_ra = float(np.mean([ras[i] for i in target_fids]))
    t_dec = float(np.mean([decs[i] for i in target_fids]))
    phase_fid = min(remaining, key=lambda i: _ang_sep_rad(ras[i], decs[i], t_ra, t_dec))
    aux_fids = [i for i in remaining if i != phase_fid]

    # Pick central unflagged antenna from flux calibrator rows.
    with _open_table(ms_path, nomodify=True) as tb_m:
        q = tb_m.query(f"FIELD_ID == {flux_fid} && ANTENNA1 != ANTENNA2 && !FLAG_ROW")
        try:
            a1 = q.getcol("ANTENNA1")
            a2 = q.getcol("ANTENNA2")
            fl = q.getcol("FLAG")
        finally:
            q.close()
    unflagged = np.any(~fl, axis=(0, 1))
    counts = np.zeros(len(ant_names), dtype=int)
    for k in np.flatnonzero(unflagged):
        counts[int(a1[k])] += 1
        counts[int(a2[k])] += 1
    good_ants = [i for i in range(len(ant_names)) if counts[i] > 0.5 * int(np.max(counts))]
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
        "refant": ant_names[refant_id],
        "nchan": nchan,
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
    from casatasks import applycal, bandpass, fluxscale, gaincal, polcal, setjy

    ms_path = workspace / "input.ms"
    ms_str = str(ms_path)
    info = _inspect_roles_and_refant(ms_path)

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

    def _tbl(suffix: str) -> str:
        p = workspace / f"cal.{suffix}"
        shutil.rmtree(p, ignore_errors=True)
        return str(p)

    def _solve_all_caltables() -> list[str]:
        # Phase-only G0 on flux/bandpass calibrator, delay K0, bandpass B0.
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

        # Complex gain G1 across flux, phase, and leakage calibrators.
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

        # Full-Stokes polarization calibration (3C286 C-band polarized model -> Kcross -> Df+QU -> Xf).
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

        # Fluxscale bootstrap.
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

    # Pass 1: solve, apply to flux calibrator, detect and flag post-cal outlier antennas (e.g. ea05).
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

    # Final full-Stokes applycal across all calibrators and target fields.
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

    _verify_unlocked(ms_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone CASA full-Stokes guide oracle solver for g_3c391_calibrate."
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
