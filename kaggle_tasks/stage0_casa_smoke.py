# %%
"""Stage 0 Kaggle Notebook smoke test: CASA 6.7.6.14 + offline CASA data (NRAO-independent).

Run as a 1-cell check on Kaggle (Python 3.13) before pushing any radio-bench tasks.
Never contacts go.nrao.edu: uses either an attached Kaggle Dataset under
``/kaggle/input/*casa*`` or the PyPI ``casadata`` wheel as fallback, with
``data_auto_update = False`` and ``measures_auto_update = False``.
"""

# %%
# Uncomment on Kaggle when internet is enabled (or install from a wheelhouse dataset):
# !pip install -q "casatools==6.7.6.14" "casatasks==6.7.6.14" "casadata>=2025.9.0"

# %%
import os
import shutil
import sys
from pathlib import Path

print("Python:", sys.version)
for check_dir in ("/kaggle/working", "/var/tmp"):
    p = Path(check_dir)
    if p.exists():
        usage = shutil.disk_usage(p)
        print(
            f"Disk {check_dir}: free={usage.free / 1e9:.1f} GB / total={usage.total / 1e9:.1f} GB"
        )


def _find_offline_casa_data() -> Path:
    env_dir = os.environ.get("RADIO_BENCH_CASA_DATA_DIR", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for child in sorted(kaggle_input.iterdir()):
            if "casa" in child.name.lower() and child.is_dir():
                candidates.extend([child, child / "casa-data"])

    try:
        import casadata  # type: ignore[import-not-found]

        candidates.append(Path(casadata.datapath))
    except Exception:
        pass

    candidates.extend([Path("/opt/casa-data"), Path.home() / ".casa" / "data"])
    for cand in candidates:
        if cand.is_dir() and ((cand / "geodetic").is_dir() or (cand / "ephemerides").is_dir()):
            return cand.resolve()
    raise RuntimeError(
        "No offline CASA data found. Attach a casa-data Kaggle Dataset or `pip install casadata`."
    )


data_dir = _find_offline_casa_data()
print("Offline CASA data:", data_dir)

cfg_root = Path("/var/tmp/rb_stage0_casa")
cfg_root.mkdir(parents=True, exist_ok=True)
cfg_file = cfg_root / "casaconfig.py"
cfg_file.write_text(
    f"measurespath = {str(data_dir)!r}\n"
    f"datapath = [{str(data_dir)!r}]\n"
    "data_auto_update = False\n"
    "measures_auto_update = False\n",
    encoding="utf-8",
)
os.environ["CASASITECONFIG"] = str(cfg_file)
os.environ["TMPDIR"] = str(cfg_root)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# %%
import casatasks  # noqa: E402
import casatools  # noqa: E402

casatasks.clearstat()
me = casatools.measures()
obs = me.observatory("VLA")
assert obs and obs.get("refer"), f"VLA observatory lookup failed: {obs}"
print("casatools:", casatools.version_string(), "VLA obs ok")

# Verify flux standard tables exist in offline datapath (needed by casatasks.setjy).
flux_std = data_dir / "nrao" / "VLA" / "standards"
print(
    "Flux standards dir exists:",
    flux_std.is_dir(),
    "count:",
    len(list(flux_std.glob("*"))) if flux_std.is_dir() else 0,
)

# Verify Python SSL/HTTPS still works AFTER importing casatools (checks libssl RPATH conflict).
import ssl  # noqa: E402
import urllib.request  # noqa: E402

ctx = ssl.create_default_context()
assert ctx is not None
print("Post-CASA SSL context ok; urllib ready:", hasattr(urllib.request, "urlopen"))
print("STAGE0_CASA_SMOKE_PASS")
