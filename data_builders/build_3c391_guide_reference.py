"""Reference bundle that the 3C391 grader ships with each task (see design_docs/GRADER-3C391-guide.md).

Run inside the CASA container:
  python build_3c391_guide_reference.py OUT IMAGE_PREFIX NOISE_AREA_NPY CAL_SUMMARY_NPZ ZERO_POINTS_JSON

IMAGE_PREFIX     the guide-data IQUV image (.image, .pb, .mask), e.g. images/loop5_guide
NOISE_AREA_NPY   the shared off-source area (bool, guide grid)
CAL_SUMMARY_NPZ  grading.guide.vis summary of the guide's calibrated 10 s MS
ZERO_POINTS_JSON calibration break values, measured from the break runs (key "zero")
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


def main(out: str, prefix: str, area_npy: str, cal_npz: str, zero_json: str) -> None:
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
    im, pb, stokes, bpx = img.load(
        prefix + ".image", prefix + ".pb", str(o / "template_I.fits"), str(scratch), CELL_ARCSEC
    )
    ref_i = img.measure_i(im, pb, stokes, bpx, area)
    ref_p = img.measure_pol(im, pb, stokes, bpx, area, mask)
    ref = {
        "cell_arcsec": CELL_ARCSEC,
        "fields": {"targets": [2, 3, 4, 5, 6, 7, 8], "leakage": 9, "all": list(range(10))},
        "calibration_zero": json.loads(Path(zero_json).read_text())["zero"],
        "image": ref_i,
        "pol_image": ref_p,
        "metadata": META_TRUTH,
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
    main(*sys.argv[1:6])
