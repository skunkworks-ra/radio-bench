"""Verifier entry point for tasks graded against the guide reduction (design_docs/GRADER-3C391-guide.md).

  python -m radio_bench.grading.guide.runner --workspace /workspace --tests-dir /tests --log-dir /logs/verifier

/tests holds task.json (task_id, stage), reference.json and the reference files. Writes reward.json
({"reward", "passed"}) and metrics.json (every measure, score and died_at)."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import traceback
from pathlib import Path

import numpy as np

from radio_bench.grading.guide import cal, img, meta, vis

PASS_MIN = 0.85
MS = "input.ms"
IMAGE = "mosaic_target"
INTENT_NEED = {  # field name -> words its scan intents must contain, if the agent set intents
    "J1331+3030": ("CALIBRATE_FLUX", "CALIBRATE_BANDPASS"),
    "J1822-0938": ("CALIBRATE_PHASE",),
    "J0319+4130": ("CALIBRATE_POL_LEAKAGE",),
}
TARGET_INTENT = ("OBSERVE_TARGET",)


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def grade_metadata(ws: Path, ref: dict) -> dict:
    p = ws / "inspect_summary.json"
    try:
        got = json.loads(p.read_text())
    except Exception as e:  # missing or broken file: every item fails
        got = {"error": f"{type(e).__name__}: {e}"}
    r = meta.check(got if isinstance(got, dict) else {}, ref["metadata"])
    n = len(r["items"])
    r["score"] = sum(v["passed"] for v in r["items"].values()) / n if n else 0.0
    return r


def grade_calibration(ws: Path, tests: Path, ref: dict) -> dict:
    f = ref["fields"]
    agent = vis.summarize(str(ws / MS), f["all"])
    guide = vis.load(str(tests / "cal_summary.npz"))
    m = cal.measure(agent, guide, f["targets"], f["leakage"], f.get("flux", 0))
    detail = m.pop("bad_kept_detail", None)
    r = cal.score(m, ref["calibration_zero"], cal.kept_fraction(agent, guide, f["targets"]))
    r["bad_kept_detail"] = detail
    return r


def _intents(ms: str) -> dict[str, set[str]]:
    from casatools import table

    tb = table()
    tb.open(ms + "/STATE")
    try:
        modes = list(tb.getcol("OBS_MODE")) if tb.nrows() else []
    finally:
        tb.close()
    tb.open(ms + "/FIELD")
    try:
        names = list(tb.getcol("NAME"))
    finally:
        tb.close()
    tb.open(ms)
    try:
        fid, sid = tb.getcol("FIELD_ID"), tb.getcol("STATE_ID")
    finally:
        tb.close()
    out: dict[str, set[str]] = {n: set() for n in names}
    for fi, si in set(zip(fid.tolist(), sid.tolist(), strict=True)):
        if 0 <= si < len(modes):
            out[names[fi]].update(w for w in str(modes[si]).replace(";", ",").split(",") if w)
    return out


def grade_intents(ws: Path, ref: dict) -> dict:
    """1 if intents were left empty (field-based bookkeeping) or set correctly; 0 if set and wrong."""
    got = _intents(str(ws / MS))
    if not any(got.values()):
        return {"score": 1.0, "set": False}
    wrong = []
    for name, words in got.items():
        need = INTENT_NEED.get(
            name, TARGET_INTENT if name in ref["metadata"]["target_fields"] else ()
        )
        if not all(any(w in x for x in words) for w in need):
            wrong.append(name)
    return {"score": 0.0 if wrong else 1.0, "set": True, "wrong_fields": wrong}


def _model_amp(ms: str, field: int) -> float:
    """Median model amplitude on a field, parallel hands. Read through split(datacolumn='model') so a
    virtual model (setjy usescratch=False) counts the same as a MODEL_DATA column."""
    from casatasks import split
    from casatools import table

    with tempfile.TemporaryDirectory(dir=str(Path(ms).resolve().parent)) as s:
        out = str(Path(s) / "model.ms")
        try:
            split(vis=ms, outputvis=out, field=str(field), datacolumn="model", keepflags=True)
        except Exception:  # no model at all, or a broken virtual model
            return float("nan")
        tb = table()
        tb.open(out)
        try:
            d, f = tb.getcol("DATA"), tb.getcol("FLAG")
        finally:
            tb.close()
    a = np.abs(d[[0, -1]])
    good = ~f[[0, -1]]
    return float(np.median(a[good])) if good.any() else float("nan")


def grade_precal(ws: Path, tests: Path, ref: dict) -> dict:
    """Apply the guide's calibration to the agent's precal output, then score what precal controls:
    the flux model, data kept, bad data kept, and scan intents."""
    from casatasks import applycal

    ms = str(ws / MS)
    g = [str(tests / "guide_caltables" / t) for t in ref["guide_applycal"]["tables"]]
    for field, gainfield, interp in ref["guide_applycal"]["per_field"]:
        applycal(
            vis=ms,
            field=field,
            gaintable=g,
            gainfield=gainfield,
            interp=interp,
            calwt=[False],
            parang=True,
            flagbackup=False,
        )
    c = grade_calibration(ws, tests, ref)
    amp = _model_amp(ms, ref["fields"].get("flux", 0))
    model_dev = abs(amp / ref["guide_model_amp"] - 1) if np.isfinite(amp) else float("nan")
    zero = ref["calibration_zero"]["amp_dev"]
    sc = {
        "flux_model": 0.0 if not np.isfinite(model_dev) else max(0.0, 1 - model_dev / zero),
        "bad_kept": c["scores"]["bad_kept"],
        "intents": grade_intents(ws, ref)["score"],
    }
    return {
        "measured": {"model_amp": amp, "model_dev": model_dev},
        "scores": sc,
        "kept": c["kept"],
        "precal_score": c["kept"] * sum(sc.values()) / len(sc),
        "died_at": [k for k, v in sc.items() if v == 0.0],
        "intents": grade_intents(ws, ref),
        "calibration_with_guide_tables": c,
    }


def grade_image(ws: Path, tests: Path, ref: dict) -> dict:
    area = np.load(tests / "noise_area.npy")
    mask = np.load(tests / "guide_mask.npy")
    image, pb = ws / f"{IMAGE}.image", ws / f"{IMAGE}.pb"
    if not image.is_dir() or not pb.is_dir():
        return {
            "image_score": 0.0,
            "died_at": ["no_image"],
            "missing": [str(p) for p in (image, pb) if not p.is_dir()],
        }
    with tempfile.TemporaryDirectory(dir=str(ws.parent if ws.parent.exists() else ws)) as s:
        im, pbv, stokes, bpx = img.load(
            str(image), str(pb), str(tests / "template_I.fits"), s, ref["cell_arcsec"]
        )
    ri = img.score_i(img.measure_i(im, pbv, stokes, bpx, area), ref["image"])
    rp = img.score_pol(img.measure_pol(im, pbv, stokes, bpx, area, mask), ref["pol_image"])
    return {
        "stokes_i": ri,
        "polarization": rp,
        "image_score": (ri["image_score"] + rp["pol_image_score"]) / 2,
        "died_at": ["I:" + d for d in ri["died_at"]] + ["pol:" + d for d in rp["died_at"]],
    }


def grade(stage: str, ws: Path, tests: Path, ref: dict) -> dict:
    r: dict = {
        "stage": stage,
        "metadata": grade_metadata(ws, ref) if (ws / "inspect_summary.json").exists() else None,
    }
    if stage == "inspect":
        r["metadata"] = grade_metadata(ws, ref)
        r["reward"] = r["metadata"]["score"]
    elif stage == "precal":
        r["precal"] = grade_precal(ws, tests, ref)
        r["reward"] = r["precal"]["precal_score"]
    elif stage == "calibrate":
        r["calibration"] = grade_calibration(ws, tests, ref)
        r["reward"] = r["calibration"]["calibration_score"]
    elif stage == "image":
        r["image"] = grade_image(ws, tests, ref)
        r["reward"] = r["image"]["image_score"]
    elif stage == "e2e":
        c = r["calibration"] = grade_calibration(ws, tests, ref)
        if c["died_at"]:  # calibration failed: the image scores 0 without being measured
            r["image"] = {"image_score": 0.0, "died_at": ["calibration:" + d for d in c["died_at"]]}
        else:
            r["image"] = grade_image(ws, tests, ref)
        r["reward"] = (c["calibration_score"] + r["image"]["image_score"]) / 2
    else:
        raise ValueError(f"unknown stage {stage!r}")
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--tests-dir", type=Path, required=True)
    ap.add_argument("--log-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    a.log_dir.mkdir(parents=True, exist_ok=True)
    task = json.loads((a.tests_dir / "task.json").read_text())
    ref = json.loads((a.tests_dir / "reference.json").read_text())
    try:
        r = grade(task["stage"], a.workspace, a.tests_dir, ref)
    except Exception as e:  # a crash in grading is a 0, with the reason kept
        r = {
            "stage": task["stage"],
            "reward": 0.0,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }
    reward = float(r["reward"]) if math.isfinite(float(r["reward"])) else 0.0
    r["task_id"] = task["task_id"]
    (a.log_dir / "metrics.json").write_text(json.dumps(_finite(r), indent=1, allow_nan=False))
    (a.log_dir / "reward.json").write_text(
        json.dumps({"reward": reward, "passed": int(reward >= PASS_MIN)})
    )
    part = (
        r.get(
            {"e2e": "calibration", "calibrate": "calibration", "inspect": "metadata"}.get(
                r["stage"], r["stage"]
            )
        )
        or {}
    )
    if r["stage"] == "inspect":
        part = {"died_at": part.get("failed")}
    print(
        json.dumps({"task_id": task["task_id"], "reward": reward, "died_at": part.get("died_at")})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
