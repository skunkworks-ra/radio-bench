"""Two-sided fault-injection tests for the `postcal`, `polcal` and `selfcal` extractors.

Each test builds a small simulated MS (10 VLA-D antennas, `casatools.simulator`, analytic point
sources at known positions), runs the extractor on a clean workspace, then on a faulted copy, and
checks that only the named observable moves.
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from radio_bench.config import (  # noqa: E402
    is_under_slash_tmp,
    load_bench_config,
    write_casaconfig_local,
)

BENCH_CFG = load_bench_config()
if is_under_slash_tmp(os.environ.get("TMPDIR", "")) or not os.environ.get("TMPDIR"):
    os.environ["TMPDIR"] = str(BENCH_CFG.tmp_dir)
Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
if is_under_slash_tmp(os.environ.get("MPLCONFIGDIR", "")) or not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = str(BENCH_CFG.mplconfig_dir)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
write_casaconfig_local(BENCH_CFG)
os.environ.setdefault("CASASITECONFIG", str(BENCH_CFG.casaconfig_path))

import casatasks  # noqa: E402
import casatools  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from radio_bench.grading.extractors.polcal import parallactic_angle_rad  # noqa: E402

C_LIGHT = 299792458.0
F0_HZ = 4.5e9
DCHAN_HZ = 4.0e6
NCHAN = 16
NSPW = 2
REF_EPOCH = "2026-04-15/02:00:00"

FIELDS = ("LEAKCAL", "ANGLECAL", "PHASECAL", "TARGET")
FIELD_DEC_DEG = {"LEAKCAL": 40.0, "ANGLECAL": 30.0, "PHASECAL": 22.0, "TARGET": 20.0}
FIELD_RA_OFFSET_H = {"LEAKCAL": -0.30, "ANGLECAL": -0.10, "PHASECAL": 0.10, "TARGET": 0.15}


def _tb_put(ms_path: Path, cols: dict[str, np.ndarray]) -> None:
    tb = casatools.table()
    opened = False
    try:
        opened = bool(tb.open(str(ms_path), nomodify=False))
        for name, arr in cols.items():
            tb.putcol(name, arr)
    finally:
        if opened:
            tb.close()
        tb.done()


def _tb_get(ms_path: Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    tb = casatools.table()
    opened = False
    try:
        opened = bool(tb.open(str(ms_path)))
        return {n: np.asarray(tb.getcol(n)) for n in names}
    finally:
        if opened:
            tb.close()
        tb.done()


def build_pol_sim_ms(
    ms_path: Path,
    *,
    linear: bool = False,
    n_blocks: int = 6,
    track_hours: float = 6.0,
    integ_s: float = 60.0,
) -> dict[str, Any]:
    """Simulate an empty 4-field, 2-SPW x 16-channel MS spanning `track_hours` (wide PA coverage)."""
    from data_builders.sim_common import load_vla_d_subset

    xs, ys, zs, diams, names = load_vla_d_subset()
    if ms_path.exists():
        shutil.rmtree(ms_path)
    me = casatools.measures()
    qa = casatools.quanta()
    sm = casatools.simulator()
    try:
        vla = me.observatory("VLA")
        me.doframe(vla)
        t_mid = qa.add(qa.quantity(REF_EPOCH), qa.quantity(track_hours / 2.0, "h"))
        me.doframe(me.epoch("UTC", t_mid))
        last = me.measure(me.epoch("UTC", t_mid), "LAST")
        lst_h = (float(last["m0"]["value"]) % 1.0) * 24.0
        sm.open(ms=str(ms_path))
        sm.setconfig(
            telescopename="VLA",
            x=xs,
            y=ys,
            z=zs,
            dishdiameter=diams,
            mount=["ALT-AZ"] * len(xs),
            antname=names,
            coordsystem="global",
            referencelocation=vla,
        )
        for s in range(NSPW):
            sm.setspwindow(
                spwname=f"spw{s}",
                freq=f"{(F0_HZ + s * NCHAN * DCHAN_HZ) / 1e9:.6f}GHz",
                deltafreq=f"{DCHAN_HZ / 1e6:.3f}MHz",
                freqresolution=f"{DCHAN_HZ / 1e6:.3f}MHz",
                nchannels=NCHAN,
                stokes="XX XY YX YY" if linear else "RR RL LR LL",
            )
        sm.setfeed(mode="perfect X Y" if linear else "perfect R L", pol=[""])
        for f in FIELDS:
            ra_h = (lst_h + FIELD_RA_OFFSET_H[f]) % 24.0
            sm.setfield(
                sourcename=f,
                sourcedirection=me.direction(
                    "J2000", f"{ra_h * 15.0:.6f}deg", f"{FIELD_DEC_DEG[f]:.6f}deg"
                ),
            )
        sm.setauto(autocorrwt=0.0)
        sm.settimes(
            integrationtime=f"{integ_s}s",
            usehourangle=False,
            referencetime=me.epoch("UTC", REF_EPOCH),
        )
        block = track_hours * 3600.0 / n_blocks
        for b in range(n_blocks):
            t = b * block
            for f, dur in (
                ("LEAKCAL", 120.0),
                ("ANGLECAL", 120.0),
                ("PHASECAL", 120.0),
                ("TARGET", 480.0),
            ):
                for s in range(NSPW):
                    sm.observe(
                        sourcename=f,
                        spwname=f"spw{s}",
                        starttime=f"{t:.1f}s",
                        stoptime=f"{t + dur:.1f}s",
                    )
                t += dur + 10.0
    finally:
        with contextlib.suppress(Exception):
            sm.close()
        sm.done()
        me.done()
        qa.done()
    casatasks.clearcal(vis=str(ms_path), addmodel=True)
    # Unique scan numbers per (block, field) so per-scan averaging is well defined.
    cols = _tb_get(ms_path, ("TIME", "FIELD_ID"))
    t_rel = cols["TIME"] - cols["TIME"].min()
    scan = (
        (np.floor(t_rel / (track_hours * 3600.0 / n_blocks)).astype(np.int32) * 10)
        + cols["FIELD_ID"].astype(np.int32)
        + 1
    )
    _tb_put(ms_path, {"SCAN_NUMBER": scan})
    return {"linear": linear}


def ms_meta(ms_path: Path) -> dict[str, np.ndarray]:
    """Row metadata plus per-row feed angle `chi` (extractor's own parallactic angle)."""
    m = _tb_get(ms_path, ("TIME", "FIELD_ID", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID", "UVW"))
    chi = np.zeros(m["TIME"].shape, dtype=np.float64)
    for fid in np.unique(m["FIELD_ID"]):
        sel = m["FIELD_ID"] == fid
        chi[sel] = parallactic_angle_rad(ms_path, int(fid), m["TIME"][sel])
    m["CHI"] = chi
    spw_freqs = []
    tb = casatools.table()
    try:
        tb.open(str(ms_path / "SPECTRAL_WINDOW"))
        for i in range(int(tb.nrows())):
            spw_freqs.append(np.asarray(tb.getcell("CHAN_FREQ", i), dtype=np.float64))
    finally:
        tb.close()
        tb.done()
    m["FREQS"] = np.stack(spw_freqs)  # (nspw, nchan); DDID == SPW in this sim
    return m


def stokes_to_feed_vis(
    stokes: dict[str, np.ndarray], chi: np.ndarray, *, linear: bool
) -> np.ndarray:
    """Feed-frame correlations `(4, nchan, nrow)` from sky-frame Stokes arrays `(nchan, nrow)`."""
    i_s, q_s, u_s, v_s = (stokes[k] for k in ("I", "Q", "U", "V"))
    if not linear:
        rot = np.exp(-2j * chi)[None, :]
        p = (q_s + 1j * u_s) * rot
        return np.stack([i_s + v_s, p, np.conj(q_s + 1j * u_s) * np.conj(rot), i_s - v_s])
    c2 = np.cos(2 * chi)[None, :]
    s2 = np.sin(2 * chi)[None, :]
    q_f = q_s * c2 + u_s * s2
    u_f = -q_s * s2 + u_s * c2
    return np.stack([i_s + q_f, u_f + 1j * v_s, u_f - 1j * v_s, i_s - q_f])


def stokes_to_sky_vis(stokes: dict[str, np.ndarray], *, linear: bool) -> np.ndarray:
    """Sky-frame (parang-corrected) correlations `(4, nchan, nrow)`."""
    return stokes_to_feed_vis(stokes, np.zeros(stokes["I"].shape[1]), linear=linear)


def corr_to_mat(vis: np.ndarray) -> np.ndarray:
    return vis.reshape(2, 2, *vis.shape[1:])


def mat_to_corr(mat: np.ndarray) -> np.ndarray:
    return mat.reshape(4, *mat.shape[2:])


def apply_jones(j1: np.ndarray, vis: np.ndarray, j2: np.ndarray) -> np.ndarray:
    """`V = J1 C J2^H` with `J (2, 2, nchan, nrow)` per row and `vis (4, nchan, nrow)`."""
    out = np.einsum("abfr,bcfr,dcfr->adfr", j1, corr_to_mat(vis), np.conj(j2))
    return mat_to_corr(out)


def feed_to_sky(vis_f: np.ndarray, chi: np.ndarray, *, linear: bool) -> np.ndarray:
    """Invert the feed rotation (what `applycal(parang=True)` does)."""
    nch = vis_f.shape[1]
    if linear:
        c = np.cos(chi)
        s = np.sin(chi)
        r = np.array([[c, s], [-s, c]], dtype=np.complex128)
    else:
        z = np.zeros_like(chi)
        r = np.array([[np.exp(-1j * chi), z], [z, np.exp(1j * chi)]])
    r_inv = np.conj(np.transpose(r, (1, 0, 2)))
    r_inv = np.broadcast_to(r_inv[:, :, None, :], (2, 2, nch, chi.size))
    return apply_jones(r_inv, vis_f, r_inv)


def point_stokes(
    m: dict[str, np.ndarray], spec: dict[str, tuple[float, float, float, float]]
) -> dict[str, np.ndarray]:
    """Phase-centre point sources per field: `spec[field] = (I, fracpol, evpa_deg, V/I)`."""
    nrow = m["TIME"].size
    out = {k: np.zeros((NCHAN, nrow)) for k in ("I", "Q", "U", "V")}
    for fid, name in enumerate(FIELDS):
        if name not in spec:
            continue
        i_jy, p, evpa, v_frac = spec[name]
        sel = m["FIELD_ID"] == fid
        out["I"][:, sel] = i_jy
        out["Q"][:, sel] = i_jy * p * math.cos(2 * math.radians(evpa))
        out["U"][:, sel] = i_jy * p * math.sin(2 * math.radians(evpa))
        out["V"][:, sel] = i_jy * v_frac
    return out


def add_noise(vis: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return vis + sigma * (rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape))


def _ec(stages: list[str], **roles: list[str]) -> Any:
    from radio_bench.grading.schema import ExtractConfig, RolesSpec

    return ExtractConfig(suite_id="unit_stage_extractors", stages=stages, roles=RolesSpec(**roles))


def _val(obs: dict[str, Any], key: str) -> Any:
    rec = obs[key]
    assert rec.status == "measured", (key, rec)
    return rec.value


@pytest.fixture(autouse=True)
def _scratch_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CWD inside pytest `--basetemp` so CASA never drops logs or TempLattice in the repo."""
    assert not str(tmp_path).startswith("/tmp")
    (tmp_path / "cwd").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path / "cwd")


@pytest.fixture(scope="module")
def empty_circ_ms(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sim_circ")
    prev = Path.cwd()
    os.chdir(root)
    try:
        build_pol_sim_ms(root / "empty.ms", linear=False)
    finally:
        os.chdir(prev)
    return root / "empty.ms"


def _copy_ws(src_ms: Path, ws: Path) -> Path:
    ws.mkdir(parents=True, exist_ok=True)
    dst = ws / "input.ms"
    shutil.copytree(src_ms, dst)
    return dst


# ---------------------------------------------------------------------------
# postcal
# ---------------------------------------------------------------------------


def _postcal_ws(
    empty_ms: Path, ws: Path, *, sigma: float = 0.05
) -> tuple[Path, dict[str, np.ndarray]]:
    ms = _copy_ws(empty_ms, ws)
    m = ms_meta(ms)
    vis = stokes_to_sky_vis(point_stokes(m, {"TARGET": (0.5, 0.0, 0.0, 0.0)}), linear=False)
    vis = add_noise(vis, sigma, seed=11).astype(np.complex64)
    _tb_put(ms, {"DATA": vis, "CORRECTED_DATA": vis})
    return ms, m


def test_postcal_spikes_flagged_spw_and_smooth_slope(empty_circ_ms: Path, tmp_path: Path) -> None:
    from radio_bench.grading.extractors import extract_workspace
    from radio_bench.grading.extractors.postcal import extract_postcal

    ec = _ec(["postcal"], targets=["TARGET"])
    sigma = 0.05

    ws0 = tmp_path / "clean"
    ms0, m = _postcal_ws(empty_circ_ms, ws0, sigma=sigma)
    clean, err0 = extract_postcal(ws0, ec)
    assert not err0, err0
    c_ratio = _val(clean, "postcal.chan_diff_std_over_mad")
    c_gt10 = _val(clean, "postcal.chan_diff_gt10sigma_frac")
    assert 0.9 < c_ratio < 1.1
    assert c_gt10 == 0.0
    assert _val(clean, "postcal.retention") == 1.0
    assert _val(clean, "postcal.strong_frac") == 0.0
    assert clean["postcal.flag_delta_frac"].status == "not_applicable"

    # Registered dispatch: extract_workspace(stages=["postcal"]) emits the same ids.
    res = extract_workspace(ws0, ec, compute_raw_hash=False)
    assert res.observables["postcal.chan_diff_std_over_mad"].value == pytest.approx(c_ratio)

    tgt_spw0 = (m["FIELD_ID"] == FIELDS.index("TARGET")) & (m["DATA_DESC_ID"] == 0)

    # Fault 1: 20-sigma spikes in 2 channels on 10% of target rows -> chan_diff moves.
    ws1 = tmp_path / "spikes"
    ms1, _ = _postcal_ws(empty_circ_ms, ws1, sigma=sigma)
    cd = _tb_get(ms1, ("CORRECTED_DATA",))["CORRECTED_DATA"]
    rows = np.flatnonzero(tgt_spw0)[::10]
    for ch in (5, 11):
        cd[:, ch, rows] += 20.0 * sigma * math.sqrt(2.0)
    _tb_put(ms1, {"CORRECTED_DATA": cd})
    spk, _ = extract_postcal(ws1, ec)
    print(
        f"[postcal] chan_diff clean={c_ratio:.4f} spikes={_val(spk, 'postcal.chan_diff_std_over_mad'):.4f}; "
        f"gt10 clean={c_gt10:.2e} spikes={_val(spk, 'postcal.chan_diff_gt10sigma_frac'):.2e}; "
        f"strong spikes={_val(spk, 'postcal.strong_frac'):.2e}"
    )
    assert _val(spk, "postcal.chan_diff_std_over_mad") > c_ratio + 0.3
    assert _val(spk, "postcal.chan_diff_gt10sigma_frac") > c_gt10 + 1e-3
    assert _val(spk, "postcal.strong_frac") > 0.0
    assert _val(spk, "postcal.retention") == 1.0

    # Fault 2: flag one SPW on the target after saving `before_rflag` -> retention and
    # flag delta move, chan_diff unchanged.
    ws2 = tmp_path / "flag_spw1"
    ms2, _ = _postcal_ws(empty_circ_ms, ws2, sigma=sigma)
    casatasks.flagmanager(vis=str(ms2), mode="save", versionname="before_rflag")
    casatasks.flagdata(vis=str(ms2), mode="manual", field="TARGET", spw="1", flagbackup=False)
    flg, _ = extract_postcal(ws2, ec)
    print(
        f"[postcal] flag spw1: retention={_val(flg, 'postcal.retention'):.4f} "
        f"flag_delta={_val(flg, 'postcal.flag_delta_frac'):.4f} "
        f"chan_diff={_val(flg, 'postcal.chan_diff_std_over_mad'):.4f}"
    )
    assert _val(flg, "postcal.retention") == pytest.approx(0.5, abs=1e-6)
    assert _val(flg, "postcal.flag_delta_frac") == pytest.approx(0.5, abs=1e-6)
    assert _val(flg, "postcal.chan_diff_std_over_mad") == pytest.approx(c_ratio, abs=0.03)
    assert set(_val(flg, "postcal.chan_diff_std_over_mad_per_spw")) == {"0"}

    # Control: a smooth amplitude slope across the band changes nothing.
    ws3 = tmp_path / "slope"
    ms3, _ = _postcal_ws(empty_circ_ms, ws3, sigma=sigma)
    cd = _tb_get(ms3, ("CORRECTED_DATA",))["CORRECTED_DATA"]
    freqs = m["FREQS"][m["DATA_DESC_ID"]].T  # (nchan, nrow)
    slope = 1.0 + 0.5 * (freqs - freqs.min()) / (freqs.max() - freqs.min())
    cd = (cd * slope[None]).astype(np.complex64)
    _tb_put(ms3, {"CORRECTED_DATA": cd})
    slp, _ = extract_postcal(ws3, ec)
    print(
        f"[postcal] slope: chan_diff={_val(slp, 'postcal.chan_diff_std_over_mad'):.4f} "
        f"mild clean={_val(clean, 'postcal.mild_frac'):.2e} slope={_val(slp, 'postcal.mild_frac'):.2e}"
    )
    assert _val(slp, "postcal.chan_diff_std_over_mad") == pytest.approx(c_ratio, abs=0.03)
    assert _val(slp, "postcal.chan_diff_gt10sigma_frac") == c_gt10
    assert _val(slp, "postcal.strong_frac") == 0.0
    assert _val(slp, "postcal.mild_frac") == pytest.approx(
        _val(clean, "postcal.mild_frac"), abs=2e-3
    )
    assert _val(slp, "postcal.retention") == 1.0


# ---------------------------------------------------------------------------
# polcal
# ---------------------------------------------------------------------------

POL_SKY = {
    "LEAKCAL": (2.0, 0.0, 0.0, 0.0),
    "ANGLECAL": (5.0, 0.10, 33.0, 0.0),
    "PHASECAL": (1.5, 0.05, -20.0, 0.0),
    "TARGET": (0.8, 0.08, 60.0, 0.02),
}
KCROSS_TRUE_NS = 6.0
XF_TRUE_DEG = 40.0


def _corrupt_feed(vis_f: np.ndarray, m: dict[str, np.ndarray], seed: int = 5) -> np.ndarray:
    """Apply per-antenna D-terms plus a cross-hand phase `Xf + 2 pi nu tau` in the feed frame."""
    rng = np.random.default_rng(seed)
    nant = int(max(m["ANTENNA1"].max(), m["ANTENNA2"].max())) + 1
    d_r = 0.05 * (rng.standard_normal(nant) + 1j * rng.standard_normal(nant)) / math.sqrt(2)
    d_l = 0.05 * (rng.standard_normal(nant) + 1j * rng.standard_normal(nant)) / math.sqrt(2)
    freqs = m["FREQS"][m["DATA_DESC_ID"]].T  # (nchan, nrow)
    phi = math.radians(XF_TRUE_DEG) + 2.0 * math.pi * freqs * KCROSS_TRUE_NS * 1e-9
    nch, nrow = freqs.shape

    def _jones(ants: np.ndarray) -> np.ndarray:
        j = np.zeros((2, 2, nch, nrow), dtype=np.complex128)
        j[0, 0] = np.exp(1j * phi)
        j[0, 1] = d_r[ants][None, :] * np.ones((nch, 1))
        j[1, 0] = d_l[ants][None, :] * np.ones((nch, 1))
        j[1, 1] = 1.0
        return j

    return apply_jones(_jones(m["ANTENNA1"]), vis_f, _jones(m["ANTENNA2"]))


def _scale_caltable(ct: Path, col: str, factor: complex | float) -> None:
    arr = _tb_get(ct, (col,))[col]
    _tb_put(ct, {col: (arr * factor).astype(arr.dtype)})


def _applycal_pol(ms: Path, ws: Path, *, parang: bool = True) -> None:
    casatasks.applycal(
        vis=str(ms),
        gaintable=[str(ws / "kcross.K"), str(ws / "dterms.D"), str(ws / "polangle.X")],
        parang=parang,
        calwt=False,
        flagbackup=False,
    )


@pytest.fixture(scope="module")
def pol_ws(empty_circ_ms: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Circular-feed workspace: corrupted DATA, CASA Kcross/Df/Xf solves, applycal, target IQUV."""
    ws = tmp_path_factory.mktemp("pol_ws")
    prev = Path.cwd()
    os.chdir(ws)
    try:
        ms = _copy_ws(empty_circ_ms, ws)
        m = ms_meta(ms)
        st = point_stokes(m, POL_SKY)
        feed = stokes_to_feed_vis(st, m["CHI"], linear=False)
        data = add_noise(_corrupt_feed(feed, m), 0.01, seed=21).astype(np.complex64)
        model_st = point_stokes(m, {k: POL_SKY[k] for k in ("LEAKCAL", "ANGLECAL")})
        model = stokes_to_sky_vis(model_st, linear=False).astype(np.complex64)
        _tb_put(ms, {"DATA": data, "CORRECTED_DATA": data, "MODEL_DATA": model})
        casatasks.gaincal(
            vis=str(ms),
            caltable=str(ws / "kcross.K"),
            field="ANGLECAL",
            gaintype="KCROSS",
            solint="inf",
            combine="scan",
            refant="ea01",
            parang=True,
        )
        casatasks.polcal(
            vis=str(ms),
            caltable=str(ws / "dterms.D"),
            field="LEAKCAL",
            poltype="Df",
            solint="inf",
            combine="scan",
            refant="ea01",
            gaintable=[str(ws / "kcross.K")],
        )
        casatasks.polcal(
            vis=str(ms),
            caltable=str(ws / "polangle.X"),
            field="ANGLECAL",
            poltype="Xf",
            solint="inf",
            combine="scan",
            refant="ea01",
            gaintable=[str(ws / "kcross.K"), str(ws / "dterms.D")],
        )
        _applycal_pol(ms, ws)
        casatasks.tclean(
            vis=str(ms),
            imagename=str(ws / "target_iquv"),
            field="TARGET",
            datacolumn="corrected",
            stokes="IQUV",
            specmode="mfs",
            deconvolver="hogbom",
            imsize=[128, 128],
            cell="3arcsec",
            niter=300,
            threshold="0Jy",
            nsigma=3.0,
            pbcor=False,
            savemodel="none",
        )
    finally:
        os.chdir(prev)
    return ws


def _pol_fault_ws(base: Path, dst: Path) -> Path:
    shutil.copytree(base, dst, ignore=shutil.ignore_patterns("target_iquv*"))
    return dst


def _wrap_deg(d: float, period: float = 180.0) -> float:
    return (d + period / 2.0) % period - period / 2.0


def test_polcal_clean_and_d_times_three(pol_ws: Path, tmp_path: Path) -> None:
    from radio_bench.grading.extractors.polcal import extract_polcal

    ec = _ec(
        ["polcal"],
        targets=["TARGET"],
        pol_leakage_cal=["LEAKCAL"],
        pol_angle_cal=["ANGLECAL"],
        phase_cal=["PHASECAL"],
    )
    t0 = time.monotonic()
    clean, err = extract_polcal(pol_ws, ec, scratch_root=tmp_path / "scratch")
    wall_total = time.monotonic() - t0
    assert not err, err
    print(
        f"[polcal] extractor wall {wall_total:.1f}s, verifier IQUV tclean wall "
        f"{_val(clean, 'pol.verifier_tclean_wall_sec'):.1f}s (3 images)"
    )
    kns = _val(clean, "pol.kcross_ns")
    assert set(kns) == {"0", "1"}
    kt = _tb_get(pol_ws / "kcross.K", ("FPARAM", "SPECTRAL_WINDOW_ID"))
    for spw, v in kns.items():
        sel = kt["SPECTRAL_WINDOW_ID"] == int(spw)
        assert v == pytest.approx(
            float(np.median(kt["FPARAM"][0, 0, sel] - kt["FPARAM"][1, 0, sel]))
        )
        # CASA's KCROSS solve (leakage not yet solved) lands within 0.7 ns of the injected delay.
        assert abs(abs(v) - KCROSS_TRUE_NS) < 0.7, kns
    leak = _val(clean, "pol.residual_leakage_frac")
    assert set(leak) == {"0", "1"} and max(leak.values()) < 0.01, leak
    assert _val(clean, "pol.leakcal_pa_spread_deg") > 90.0
    for spw, evpa in _val(clean, "pol.anglecal_evpa_deg").items():
        assert _wrap_deg(evpa - 33.0) == pytest.approx(0.0, abs=1.0), (spw, evpa)
    for frac in _val(clean, "pol.anglecal_fracpol").values():
        assert frac == pytest.approx(0.10, abs=0.005)
    assert _val(clean, "pol.phasecal_fracpol") == pytest.approx(0.05, abs=0.005)
    assert _wrap_deg(_val(clean, "pol.phasecal_evpa_deg") + 20.0) == pytest.approx(0.0, abs=2.0)
    assert _val(clean, "pol.target_fracpol") == pytest.approx(0.08, abs=0.01)
    assert _wrap_deg(_val(clean, "pol.target_evpa_deg") - 60.0) == pytest.approx(0.0, abs=3.0)
    assert _val(clean, "pol.target_v_over_i") == pytest.approx(0.02, abs=0.01)

    # Fault: D-terms x3 at apply time -> residual leakage and |D| move; the PA spread does not.
    ws = _pol_fault_ws(pol_ws, tmp_path / "d_x3")
    _scale_caltable(ws / "dterms.D", "CPARAM", 3.0)
    _applycal_pol(ws / "input.ms", ws)
    ec_leak = _ec(["polcal"], pol_leakage_cal=["LEAKCAL"])
    bad, _ = extract_polcal(ws, ec_leak, scratch_root=tmp_path / "scratch")
    bad_leak = _val(bad, "pol.residual_leakage_frac")
    print(
        f"[polcal] kcross_ns={kns} leak clean={leak} Dx3={bad_leak}; "
        f"|D| median clean={_val(clean, 'pol.dterm_amp_median'):.4f} Dx3={_val(bad, 'pol.dterm_amp_median'):.4f}; "
        f"PA spread={_val(clean, 'pol.leakcal_pa_spread_deg'):.1f} deg"
    )
    print(
        f"[polcal] clean anglecal evpa={_val(clean, 'pol.anglecal_evpa_deg')} "
        f"frac={_val(clean, 'pol.anglecal_fracpol')} phasecal frac={_val(clean, 'pol.phasecal_fracpol'):.4f} "
        f"evpa={_val(clean, 'pol.phasecal_evpa_deg'):.2f} target frac={_val(clean, 'pol.target_fracpol'):.4f} "
        f"evpa={_val(clean, 'pol.target_evpa_deg'):.2f} v/i={_val(clean, 'pol.target_v_over_i'):.4f}"
    )
    assert all(bad_leak[s] > 5.0 * max(leak[s], 0.01) for s in leak), (leak, bad_leak)
    assert _val(bad, "pol.dterm_amp_median") == pytest.approx(
        3.0 * _val(clean, "pol.dterm_amp_median"), rel=1e-4
    )
    assert _val(bad, "pol.leakcal_pa_spread_deg") == pytest.approx(
        _val(clean, "pol.leakcal_pa_spread_deg")
    )


def test_polcal_xf_offset_kcross_negated_and_parang_off(pol_ws: Path, tmp_path: Path) -> None:
    from radio_bench.grading.extractors.polcal import extract_polcal

    ec = _ec(["polcal"], pol_angle_cal=["ANGLECAL"], phase_cal=["PHASECAL"])
    clean, err = extract_polcal(pol_ws, ec, scratch_root=tmp_path / "scratch")
    assert not err, err
    c_evpa = _val(clean, "pol.anglecal_evpa_deg")
    c_frac = _val(clean, "pol.anglecal_fracpol")
    c_pc_frac = _val(clean, "pol.phasecal_fracpol")

    # Fault: psi offset on Xf -> EVPA shifts by psi / 2 (circular); fracpol unchanged.
    psi = 30.0
    ws = _pol_fault_ws(pol_ws, tmp_path / "xf_offset")
    _scale_caltable(ws / "polangle.X", "CPARAM", complex(np.exp(1j * math.radians(psi))))
    _applycal_pol(ws / "input.ms", ws)
    xf, _ = extract_polcal(ws, ec, scratch_root=tmp_path / "scratch")
    print(
        f"[polcal] Xf +{psi} deg: anglecal evpa clean={c_evpa} fault={_val(xf, 'pol.anglecal_evpa_deg')}"
    )
    for spw, evpa in _val(xf, "pol.anglecal_evpa_deg").items():
        assert abs(_wrap_deg(evpa - c_evpa[spw])) == pytest.approx(psi / 2.0, abs=1.0)
        assert _val(xf, "pol.anglecal_fracpol")[spw] == pytest.approx(c_frac[spw], abs=0.003)
    assert abs(
        _wrap_deg(_val(xf, "pol.phasecal_evpa_deg") - _val(clean, "pol.phasecal_evpa_deg"))
    ) == pytest.approx(psi / 2.0, abs=2.0)

    # Fault: negated Kcross -> residual cross-hand delay depolarizes the phase calibrator.
    ws = _pol_fault_ws(pol_ws, tmp_path / "kcross_neg")
    _scale_caltable(ws / "kcross.K", "FPARAM", -1.0)
    _applycal_pol(ws / "input.ms", ws)
    kn, _ = extract_polcal(ws, ec, scratch_root=tmp_path / "scratch")
    print(
        f"[polcal] Kcross negated: phasecal frac clean={c_pc_frac:.4f} fault={_val(kn, 'pol.phasecal_fracpol'):.4f}"
    )
    assert _val(kn, "pol.phasecal_fracpol") < 0.6 * c_pc_frac
    assert all(v < 0 for v in _val(kn, "pol.kcross_ns").values()) != all(
        v < 0 for v in _val(clean, "pol.kcross_ns").values()
    )

    # Fault: applycal parang=False -> Q/U rotate with chi across scans, EVPA smears.
    ws = _pol_fault_ws(pol_ws, tmp_path / "parang_off")
    _applycal_pol(ws / "input.ms", ws, parang=False)
    po, _ = extract_polcal(ws, ec, scratch_root=tmp_path / "scratch")
    print(
        f"[polcal] parang=False: anglecal frac clean={c_frac} fault={_val(po, 'pol.anglecal_fracpol')} "
        f"evpa fault={_val(po, 'pol.anglecal_evpa_deg')}"
    )
    for spw, frac in _val(po, "pol.anglecal_fracpol").items():
        assert frac < 0.6 * c_frac[spw]
    assert any(
        abs(_wrap_deg(v - c_evpa[s])) > 3.0 for s, v in _val(po, "pol.anglecal_evpa_deg").items()
    )


def test_polcal_linear_feed_residual_leakage(tmp_path: Path) -> None:
    """Linear branch: sky-frame corrected data with and without residual feed-frame leakage."""
    from radio_bench.grading.extractors.polcal import extract_polcal

    prev = Path.cwd()
    os.chdir(tmp_path)
    try:
        build_pol_sim_ms(tmp_path / "lin.ms", linear=True)
    finally:
        os.chdir(prev)
    m = ms_meta(tmp_path / "lin.ms")
    st = point_stokes(m, {"LEAKCAL": (2.0, 0.03, 15.0, 0.0)})
    sky = stokes_to_sky_vis(st, linear=True)
    ec = _ec(["polcal"], pol_leakage_cal=["LEAKCAL"])

    ws0 = tmp_path / "lin_clean"
    ms0 = _copy_ws(tmp_path / "lin.ms", ws0)
    _tb_put(ms0, {"CORRECTED_DATA": add_noise(sky, 0.01, seed=3).astype(np.complex64)})
    clean, err = extract_polcal(ws0, ec, run_tclean=False)
    assert not err, err
    c_leak = _val(clean, "pol.residual_leakage_frac")
    assert max(c_leak.values()) < 0.01, c_leak

    feed = stokes_to_feed_vis(st, m["CHI"], linear=True)
    rng = np.random.default_rng(5)
    nant = int(m["ANTENNA2"].max()) + 1
    d_x = 0.05 * (rng.standard_normal(nant) + 1j * rng.standard_normal(nant)) / math.sqrt(2)
    d_y = 0.05 * (rng.standard_normal(nant) + 1j * rng.standard_normal(nant)) / math.sqrt(2)
    nrow = m["TIME"].size

    def _dj(ants: np.ndarray) -> np.ndarray:
        j = np.zeros((2, 2, NCHAN, nrow), dtype=np.complex128)
        j[0, 0] = 1.0
        j[1, 1] = 1.0
        j[0, 1] = d_x[ants][None, :]
        j[1, 0] = d_y[ants][None, :]
        return j

    leaky = apply_jones(_dj(m["ANTENNA1"]), feed, _dj(m["ANTENNA2"]))
    corr = feed_to_sky(leaky, m["CHI"], linear=True)
    ws1 = tmp_path / "lin_leaky"
    ms1 = _copy_ws(tmp_path / "lin.ms", ws1)
    _tb_put(ms1, {"CORRECTED_DATA": add_noise(corr, 0.01, seed=3).astype(np.complex64)})
    bad, _ = extract_polcal(ws1, ec, run_tclean=False)
    b_leak = _val(bad, "pol.residual_leakage_frac")
    print(f"[polcal] linear leak clean={c_leak} leaky={b_leak}")
    assert all(b_leak[s] > 0.04 for s in b_leak), b_leak


# ---------------------------------------------------------------------------
# selfcal
# ---------------------------------------------------------------------------

SC_TCLEAN = {
    "field": "TARGET",
    "datacolumn": "corrected",
    "specmode": "mfs",
    "deconvolver": "hogbom",
    "imsize": [160, 160],
    "cell": "3arcsec",
    "weighting": "briggs",
    "robust": 0.5,
    "niter": 400,
    "threshold": "0Jy",
    "nsigma": 3.0,
    "pbcor": True,
}


def _selfcal_ws(
    empty_ms: Path, ws: Path, *, phase_rms_deg: float = 0.0, flip_ant: int | None = None
) -> Path:
    """First image -> phase-only `pcal1.g` (solint=inf, per scan) -> applycal -> `_sc1` image."""
    ms = _copy_ws(empty_ms, ws)
    m = ms_meta(ms)
    nrow = m["TIME"].size
    tgt = m["FIELD_ID"] == FIELDS.index("TARGET")
    # 0.5 Jy at the phase centre plus 0.1 Jy at (+60", +42"), both on the 3" pixel grid.
    freqs = m["FREQS"][m["DATA_DESC_ID"]].T
    l_off, m_off = math.radians(60.0 / 3600.0), math.radians(42.0 / 3600.0)
    u_l = m["UVW"][0][None, :] * freqs / C_LIGHT
    v_l = m["UVW"][1][None, :] * freqs / C_LIGHT
    i_vis = 0.5 + 0.1 * np.exp(-2j * math.pi * (u_l * l_off + v_l * m_off))
    vis = np.zeros((4, NCHAN, nrow), dtype=np.complex128)
    vis[0][:, tgt] = i_vis[:, tgt]
    vis[3][:, tgt] = i_vis[:, tgt]
    if phase_rms_deg > 0.0:
        rng = np.random.default_rng(31)
        scans = _tb_get(ms, ("SCAN_NUMBER",))["SCAN_NUMBER"]
        nant = int(m["ANTENNA2"].max()) + 1
        uscans = np.unique(scans)
        ph = np.radians(phase_rms_deg) * rng.standard_normal((uscans.size, nant))
        ph[:, 0] = 0.0
        sidx = np.searchsorted(uscans, scans)
        g = np.exp(1j * (ph[sidx, m["ANTENNA1"]] - ph[sidx, m["ANTENNA2"]]))
        vis *= g[None, None, :]
    sigma = 0.02
    vis = add_noise(vis, sigma, seed=41).astype(np.complex64)
    # WEIGHT = 1 / sigma^2 so CASA's solution SNR reflects the injected noise.
    _tb_put(
        ms,
        {
            "DATA": vis,
            "CORRECTED_DATA": vis,
            "SIGMA": np.full((4, nrow), sigma, dtype=np.float32),
            "WEIGHT": np.full((4, nrow), 1.0 / sigma**2, dtype=np.float32),
        },
    )
    casatasks.tclean(vis=str(ms), imagename=str(ws / "tgt"), savemodel="modelcolumn", **SC_TCLEAN)
    casatasks.gaincal(
        vis=str(ms),
        caltable=str(ws / "pcal1.g"),
        field="TARGET",
        solint="inf",
        refant="ea01",
        gaintype="G",
        calmode="p",
        minsnr=3.0,
    )
    if flip_ant is not None:
        g_t = _tb_get(ws / "pcal1.g", ("CPARAM", "ANTENNA1"))
        cp = g_t["CPARAM"].copy()
        cp[:, :, g_t["ANTENNA1"] == flip_ant] *= -1.0
        _tb_put(ws / "pcal1.g", {"CPARAM": cp})
    casatasks.applycal(
        vis=str(ms),
        field="TARGET",
        gaintable=[str(ws / "pcal1.g")],
        interp=["nearest"],
        calwt=False,
        flagbackup=False,
    )
    casatasks.tclean(vis=str(ms), imagename=str(ws / "tgt_sc1"), savemodel="none", **SC_TCLEAN)
    return ws


def test_selfcal_phase_noise_flip_and_identical(empty_circ_ms: Path, tmp_path: Path) -> None:
    from radio_bench.grading.extractors.selfcal import extract_selfcal

    ec = _ec(["selfcal"], targets=["TARGET"])

    # Clean: no phase errors in the data -> solutions are noise -> phase_noise_ratio ~ 1.
    ws_c = _selfcal_ws(empty_circ_ms, tmp_path / "clean")
    clean, err = extract_selfcal(ws_c, ec)
    assert not err, err
    pnr_clean = _val(clean, "selfcal.phase_noise_ratio")
    print(f"[selfcal] clean phase_noise_ratio={pnr_clean:.3f}")
    assert 0.6 < pnr_clean < 1.6
    assert _val(clean, "selfcal.rms_ratio") == pytest.approx(1.0, abs=0.05)
    assert _val(clean, "selfcal.amp_dev_from_unity_max") < 1e-5
    assert _val(clean, "selfcal.solution_flagged_frac") == 0.0
    assert clean["selfcal.pol_phase_diff_deg"].status == "not_applicable"
    assert _val(clean, "selfcal.after_rms_over_thermal_floor") > 0.0

    # Fault: real per-antenna phase errors -> solutions track signal -> phase_noise_ratio >> 1,
    # and the after image improves.
    ws_p = _selfcal_ws(empty_circ_ms, tmp_path / "phase_errors", phase_rms_deg=30.0)
    ph, _ = extract_selfcal(ws_p, ec)
    print(f"[selfcal] phase-error phase_noise_ratio={_val(ph, 'selfcal.phase_noise_ratio'):.3f}")
    assert _val(ph, "selfcal.phase_noise_ratio") > 5.0 * pnr_clean
    assert _val(ph, "selfcal.rms_ratio") < 0.8
    assert _val(ph, "selfcal.dr_ratio") > 1.2

    # Fault: 180 deg phase flip on one antenna's solutions -> worse after image.
    ws_f = _selfcal_ws(empty_circ_ms, tmp_path / "flip", flip_ant=3)
    fl, _ = extract_selfcal(ws_f, ec)
    print(
        f"[selfcal] phase errors rms_ratio={_val(ph, 'selfcal.rms_ratio'):.3f} dr_ratio={_val(ph, 'selfcal.dr_ratio'):.3f}; "
        f"flip rms_ratio={_val(fl, 'selfcal.rms_ratio'):.3f} dr_ratio={_val(fl, 'selfcal.dr_ratio'):.3f} "
        f"peak_ratio={_val(fl, 'selfcal.peak_ratio'):.3f}; clean rms_ratio={_val(clean, 'selfcal.rms_ratio'):.4f} "
        f"floor={_val(clean, 'selfcal.after_rms_over_thermal_floor'):.3f}"
    )
    assert _val(fl, "selfcal.rms_ratio") > 1.0
    assert _val(fl, "selfcal.dr_ratio") < 1.0
    assert _val(fl, "selfcal.peak_ratio") < 1.0

    # Control: an after image identical to the before image -> every ratio is exactly 1.
    ws_i = tmp_path / "identical"
    shutil.copytree(ws_c, ws_i, ignore=shutil.ignore_patterns("tgt_sc1*"))
    for p in sorted(ws_i.glob("tgt.*")):
        shutil.copytree(p, ws_i / p.name.replace("tgt.", "tgt_sc1.", 1))
    ident, _ = extract_selfcal(ws_i, ec)
    for key in ("rms_ratio", "dr_ratio", "peak_ratio", "integrated_flux_ratio"):
        assert _val(ident, f"selfcal.{key}") == pytest.approx(1.0, abs=1e-12), key
