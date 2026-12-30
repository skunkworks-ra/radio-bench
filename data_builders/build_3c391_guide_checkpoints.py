"""Task starting points for 3C391 taken from the CASA 5.4.0 guide reduction (not our old one).

  raw/            the untouched archive MS (inspect, precal, e2e start here)
  post_precal/    the guide's MS after its pre-calibration steps: scan 1, ea13+ea15 flagged, quack 10 s,
                  flux model set on J1331+3030 (written into MODEL_DATA, not
                  the guide's virtual model, which points at an absolute path) (calibrate starts here); no antenna positions
  post_calibrate/ the guide's calibrated, split target MS (image starts here)

Run inside the CASA container: python build_3c391_guide_checkpoints.py OUT_DIR GUIDE_DIR TGZ GUIDE_TEXT
GUIDE_DIR holds the finished guide reduction made without antenna positions (3c391_ctm_mosaic_spw0.ms)."""

from __future__ import annotations

import ast
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

MS = "3c391_ctm_mosaic_10s_spw0.ms"


def guide_steps(text: str):
    """Guide CASA calls in order, up to the first calibration solve (gaincal)."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    for block in re.findall(r"<source[^>]*>(.*?)</source>", text, flags=re.S):
        block = html.unescape(block)
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        for node in tree.body:
            call = node.value if isinstance(node, (ast.Expr, ast.Assign)) else None
            name = (
                call.func.id
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                else ""
            )
            if name == "gaincal":
                return
            if name in ("flagdata", "setjy", "gencal"):
                yield name, ast.get_source_segment(block, node)


def main(out: str, guide_dir: str, tgz: str, guide_text: str) -> None:
    out_p, g = Path(out), Path(guide_dir)
    raw = out_p / "raw"
    raw.mkdir(parents=True)
    subprocess.run(["tar", "xzf", tgz, "--no-same-owner", "-C", str(raw)], check=True)
    (raw / MS).rename(raw / "input.ms")

    pre = out_p / "post_precal"
    pre.mkdir()
    shutil.copytree(raw / "input.ms", pre / MS)
    import os

    from casatasks import clearstat, flagdata, setjy
    from casatools import table

    def _flush_ms(ms_dir: Path) -> None:
        clearstat()
        tb = table()
        for sub in (
            "",
            "SPECTRAL_WINDOW",
            "DATA_DESCRIPTION",
            "POLARIZATION",
            "FIELD",
            "ANTENNA",
            "STATE",
        ):
            target = ms_dir / sub if sub else ms_dir
            if not (target / "table.dat").is_file():
                continue
            tb.open(str(target), nomodify=False)
            try:
                tb.flush()
            finally:
                tb.close()
                tb.done()
        clearstat()

    cwd = os.getcwd()
    os.chdir(pre)
    try:
        ran = []
        for name, code in guide_steps(Path(guide_text).read_text()):
            if (
                name == "gencal"
            ):  # no antenna positions: agents have no internet (Preshanth 2026-12-03)
                ran.append("SKIP " + code)
                continue
            if "listmodels" in code:
                continue
            if (
                name == "setjy"
            ):  # the guide's virtual model points at an absolute path that breaks when the MS moves
                code = code.replace("usescratch=False", "usescratch=True")
            exec(code, {"flagdata": flagdata, "setjy": setjy})
            ran.append(code)
    finally:
        os.chdir(cwd)
    _flush_ms(pre / MS)
    (pre / MS).rename(pre / "input.ms")
    if (pre / (MS + ".flagversions")).is_dir():
        (pre / (MS + ".flagversions")).rename(pre / "input.ms.flagversions")
    (pre / "steps_run.txt").write_text("\n".join(ran) + "\n")

    post = out_p / "post_calibrate"
    post.mkdir()
    src_split = g / "3c391_ctm_mosaic_spw0.ms"
    _flush_ms(src_split)
    shutil.copytree(src_split, post / "input.ms")
    print("CHECKPOINTS_OK")


if __name__ == "__main__":
    main(*sys.argv[1:5])
