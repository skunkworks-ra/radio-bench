"""Standalone CASA 6.7.6.14 full-Stokes IQUV mosaic oracle solver for g_3c391_image."""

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


def _inspect_target_geometry(ms_path: Path) -> dict[str, Any]:
    import numpy as np

    with _open_table(ms_path, nomodify=True) as tb_m:
        cols = set(tb_m.colnames())
        datacolumn = "corrected" if "CORRECTED_DATA" in cols else "data"

    with _open_table(ms_path / "FIELD", nomodify=True) as tb_f:
        nfields = int(tb_f.nrows())
        phase_dir = tb_f.getcol("PHASE_DIR")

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
    if not target_fids:
        target_fids = list(range(nfields))

    # Mean direction on unit sphere.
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

    field_sel = "" if len(target_fids) == nfields else ",".join(str(i) for i in target_fids)
    return {
        "datacolumn": datacolumn,
        "field_sel": field_sel,
        "phasecenter": phasecenter,
    }


def run_solver(workspace: Path) -> None:
    from casatasks import tclean

    ms_path = workspace / "input.ms"
    info = _inspect_target_geometry(ms_path)

    imagename = str(workspace / "mosaic_target")
    for suffix in (".image", ".pb", ".psf", ".residual", ".model", ".mask", ".sumwt", ".weight"):
        shutil.rmtree(imagename + suffix, ignore_errors=True)

    # Two-stage multiscale full-Stokes IQUV mosaic deconvolution matching the guide grid.
    common_kw: dict[str, Any] = dict(
        vis=str(ms_path),
        imagename=imagename,
        field=info["field_sel"],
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
        datacolumn=info["datacolumn"],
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

    # Phase 1: broad scales including 54 px for extended SNR shell emission.
    tclean(
        scales=[0, 6, 18, 54],
        niter=12000,
        cycleniter=2500,
        nmajor=8,
        threshold="1.5mJy",
        restart=False,
        **common_kw,
    )

    # Phase 2: refine without the largest scale down to the guide 1.0 mJy threshold.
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
        description="Standalone CASA full-Stokes IQUV oracle solver for g_3c391_image."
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
