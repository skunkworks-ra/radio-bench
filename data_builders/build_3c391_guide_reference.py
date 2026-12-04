"""Reference bundle that the 3C391 grader ships with each task (see design_docs/GRADER-3C391-guide.md).

Run inside the CASA container:
  python build_3c391_guide_reference.py OUT IMAGE_PREFIX NOISE_AREA_NPY CAL_SUMMARY_NPZ ZERO_POINTS_JSON GUIDE_DIR POST_PRECAL_MS

IMAGE_PREFIX     the guide-data IQUV image (.image, .pb, .mask), e.g. images/loop5_guide
NOISE_AREA_NPY   the shared off-source area (bool, guide grid)
CAL_SUMMARY_NPZ  grading.guide.vis summary of the guide's calibrated 10 s MS
ZERO_POINTS_JSON calibration break values, measured from the break runs (key "zero")
GUIDE_DIR        the finished guide reduction (its calibration tables are copied in)
POST_PRECAL_MS   the guide's post-precal MS (to read the flux model amplitude)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from radio_bench.grading.guide import img  # noqa: E402

CELL_ARCSEC = 2.5
META_TRUTH = {
    "flux_calibrator": "J1331+3030",
    "bandpass_calibrator": "J1331+3030",
    "phase_calibrator": "J1822-0938",
    "pol_leakage_calibrator": "J0319+4130",
    "target_fields": [f"3C391 C{i}" for i in range(1, 8)],
    "dead_antennas": ["ea13"],
    "bandpass_min_elevation_deg": 34.8654,
}


INTENTS = {  # field -> words its scan intents must contain, if the agent set intents; "_targets" for every target
    "J1331+3030": ["CALIBRATE_FLUX", "CALIBRATE_BANDPASS"],
    "J1822-0938": ["CALIBRATE_PHASE"],
    "J0319+4130": ["CALIBRATE_POL_LEAKAGE"],
    "_targets": ["OBSERVE_TARGET"],
}
GUIDE_TABLES = [
    "fluxscale1",
    "K0",
    "B0",
    "Kcross",
    "D2",
    "X1",
]  # no antenna positions (agents have no internet)
GUIDE_APPLY = [  # field, gainfield, interp: the guide's final applycal calls (CASA 5.4.0 guide, run.log RUN 40-41)
    ["J1331+3030", ["J1331+3030", "", "", "", "", ""], ["nearest", "", "", "", "", ""]],
    ["J0319+4130", ["J0319+4130", "", "", "", "", ""], ["nearest", "", "", "", "", ""]],
    ["J1822-0938", ["J1822-0938", "", "", "", "", ""], ["nearest", "", "", "", "", ""]],
    ["2~8", ["J1822-0938", "", "", "", "", ""], ["linear", "", "", "", "", ""]],
]


def main(
    out: str,
    prefix: str,
    area_npy: str,
    cal_npz: str,
    zero_json: str,
    guide_dir: str,
    post_precal_ms: str,
) -> None:
    from casatasks import exportfits, imsubimage
    from casatools import image

    o = Path(out)
    o.mkdir(parents=True)
    scratch = o / "scratch"
    scratch.mkdir()
    imsubimage(imagename=prefix + ".image", outfile=str(scratch / "I.im"), stokes="I")
    exportfits(imagename=str(scratch / "I.im"), fitsimage=str(o / "template_I.fits"), dropdeg=False)
    area = np.load(area_npy)
    np.save(o / "noise_area.npy", area)
    ia = image()
    ia.open(prefix + ".mask")
    try:
        mask = np.squeeze(ia.getchunk())[:, :, 0] > 0.5
    finally:
        ia.close()
    np.save(o / "guide_mask.npy", mask)
    shutil.copy(cal_npz, o / "cal_summary.npz")
    (o / "guide_caltables").mkdir()
    tables = []
    for t in GUIDE_TABLES:
        name = f"3c391_ctm_mosaic_10s_spw0.{t}"
        shutil.copytree(Path(guide_dir) / name, o / "guide_caltables" / name)
        tables.append(name)
    from radio_bench.grading.guide.runner import _model_amp

    model_amp = _model_amp(post_precal_ms, 0)
    im, pb, stokes, bpx = img.load(
        prefix + ".image", prefix + ".pb", str(o / "template_I.fits"), str(scratch), CELL_ARCSEC
    )
    ref_i = img.measure_i(im, pb, stokes, bpx, area)
    ref_p = img.measure_pol(im, pb, stokes, bpx, area, mask)
    ref = {
        "cell_arcsec": CELL_ARCSEC,
        "fields": {
            "targets": [2, 3, 4, 5, 6, 7, 8],
            "leakage": 9,
            "flux": 0,
            "all": list(range(10)),
        },
        "guide_applycal": {"tables": tables, "per_field": GUIDE_APPLY},
        "guide_model_amp": model_amp,
        "calibration_zero": json.loads(Path(zero_json).read_text())["zero"],
        "image": ref_i,
        "pol_image": ref_p,
        "metadata": META_TRUTH,
        "intents": INTENTS,
        "source": {
            "image": prefix,
            "noise_area": area_npy,
            "cal_summary": cal_npz,
            "zero_points": zero_json,
        },
    }
    (o / "reference.json").write_text(json.dumps(ref, indent=1))
    shutil.rmtree(scratch)
    print("REFERENCE_OK", json.dumps({"image": ref_i, "pol_image": ref_p}))


if __name__ == "__main__":
    main(*sys.argv[1:8])
