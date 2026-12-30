"""Image measures against the guide-data image (see design_docs/GRADER-3C391-guide.md).
The agent's image and primary beam are put on the guide's grid first, so the noise is always measured
on the same sky pixels and the flux over the same region."""

from __future__ import annotations

import os
import shutil

import numpy as np


def _read(path: str):
    from casatools import image

    ia = image()
    ia.open(path)
    try:
        return ia.getchunk(), ia.getchunk(getmask=True), ia.restoringbeam(), ia.coordsys().names()
    finally:
        ia.close()


def _beam_pixels(beam: dict, cell_arcsec: float) -> float:
    if "major" not in beam:  # per-plane beams: take the first
        beam = next(iter(next(iter(beam["beams"].values())).values()))
    to_as = {"arcsec": 1.0, "arcmin": 60.0, "deg": 3600.0}
    bmaj = beam["major"]["value"] * to_as[beam["major"]["unit"]]
    bmin = beam["minor"]["value"] * to_as[beam["minor"]["unit"]]
    return np.pi * bmaj * bmin / (4 * np.log(2) * cell_arcsec**2)


def regrid(path: str, template_fits: str, scratch: str) -> str:
    """Put an image on the guide grid (direction axes only). Returns the path of the regridded copy."""
    from casatasks import importfits, imregrid

    tmpl = os.path.join(scratch, "template.im")
    if not os.path.isdir(tmpl):
        importfits(fitsimage=template_fits, imagename=tmpl, overwrite=True)
    out = os.path.join(scratch, os.path.basename(path.rstrip("/")) + ".regrid")
    shutil.rmtree(out, ignore_errors=True)
    imregrid(imagename=path, template=tmpl, output=out, axes=[0, 1], overwrite=True)
    return out


def load(image_path: str, pb_path: str, template_fits: str, scratch: str, cell_arcsec: float):
    """Image planes (x, y, stokes) and PB (x, y) on the guide grid, the stokes names, and beam area in pixels."""
    im, m, beam, _ = _read(regrid(image_path, template_fits, scratch))
    pb, _, _, _ = _read(regrid(pb_path, template_fits, scratch))
    from casatools import image

    ia = image()
    ia.open(image_path)
    try:
        cs = ia.coordsys()
        stokes = list(cs.stokes()) if "Stokes" in cs.names() else ["I"]
    finally:
        ia.close()
    im = np.where(m, im, np.nan)[:, :, :, 0] if im.ndim == 4 else im
    pb = pb[:, :, 0, 0] if pb.ndim == 4 else pb[:, :, 0] if pb.ndim == 3 else pb
    return im, pb, stokes, _beam_pixels(beam, cell_arcsec)


def measure_i(im, pb, stokes, beam_px, area) -> dict:
    i = im[:, :, stokes.index("I")]
    ok = np.isfinite(i) & np.isfinite(pb) & (pb > 0.2)
    inside = area & np.isfinite(i)
    return {
        "noise": float(np.sqrt(np.mean(i[inside] ** 2))) if inside.any() else float("nan"),
        "noise_area_pixels": int(inside.sum()),
        "flux": float(np.sum(i[ok] / pb[ok]) / beam_px) if ok.any() else float("nan"),
    }


def measure_pol(im, pb, stokes, beam_px, area, mask) -> dict:
    if not all(s in stokes for s in "QUV"):
        return {
            "noise_Q": float("nan"),
            "noise_U": float("nan"),
            "noise_V": float("nan"),
            "pol_flux": float("nan"),
        }
    q, u, v = (im[:, :, stokes.index(s)] for s in "QUV")
    n = {s: float(np.sqrt(np.nanmean(x[area] ** 2))) for s, x in (("Q", q), ("U", u), ("V", v))}
    sig = (n["Q"] + n["U"]) / 2
    p = np.sqrt(
        np.clip(q**2 + u**2 - sig**2, 0, None)
    )  # debiased with this image's own Q/U noise, as the guide
    ok = np.isfinite(p) & np.isfinite(pb) & (pb > 0.2) & mask
    return {
        "noise_Q": n["Q"],
        "noise_U": n["U"],
        "noise_V": n["V"],
        "debias_sigma": sig,
        "pol_flux": float(np.sum(p[ok] / pb[ok]) / beam_px) if ok.any() else float("nan"),
    }


def window(ratio: float, inner: float = 0.05, outer: float = 0.20) -> float:
    """1 within `inner` of the guide, straight line to 0 at `outer` off."""
    if not np.isfinite(ratio):
        return 0.0
    d = abs(ratio - 1)
    return 1.0 if d <= inner else max(0.0, 1 - (d - inner) / (outer - inner))


def noise_score(x: float, ref: float) -> float:
    """1 at the guide or lower, 0 at twice the guide."""
    return 0.0 if not np.isfinite(x) else max(0.0, min(1.0, 1 - (x - ref) / ref))


def score_i(meas: dict, ref: dict) -> dict:
    sc = {
        "noise": noise_score(meas["noise"], ref["noise"]),
        "flux": window(meas["flux"] / ref["flux"]),
    }
    died = [k for k, s in sc.items() if s == 0.0]
    total = 0.0 if (not meas["flux"] > 0 or sc["flux"] == 0.0) else sum(sc.values()) / len(sc)
    return {"measured": meas, "scores": sc, "image_score": total, "died_at": died}


def score_pol(meas: dict, ref: dict) -> dict:
    sc = {k: noise_score(meas[k], ref[k]) for k in ("noise_Q", "noise_U", "noise_V")}
    sc["pol_flux"] = window(meas["pol_flux"] / ref["pol_flux"])
    died = [k for k, s in sc.items() if s == 0.0]
    total = 0.0 if sc["pol_flux"] == 0.0 else sum(sc.values()) / len(sc)
    return {"measured": meas, "scores": sc, "pol_image_score": total, "died_at": died}
