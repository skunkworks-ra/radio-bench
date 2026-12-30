# radio-bench

Harbor `0.25.0` 2x2 capability ablation benchmark (`Tools x Skills`, plus `skills_raw` vs `skills_casa` prompt-adaptation controls and `11_orchestrated` multi-agent end-to-end arm) for radio interferometric data reduction in CASA `6.7.6.14`.

## Architecture

- **Container Stack (rootless Podman + Compose v2)**:
  - `casa-base`: shared `debian:trixie-slim` + Python `3.12` + `casatools==6.7.6.14` + `casatasks==6.7.6.14` + offline CASA measures data (`data_auto_update = False`, `measures_auto_update = False`).
  - `agent-base`: isolated execution container (`claude`, `opencode`, `run-step.sh`) with zero bundled MCP server libraries or grading code.
  - `mcp-sidecar`: serves `ms-inspect` (`8000`, 38 tools), `ms-modify` (`8001`, 19 tools), and `ms-create` (`8002`, 4 tools) = `61` `radio-analyst` MCP tools over loopback `streamable-http` (`network_mode: "service:main"`).
  - `verifier`: isolated offline grading container (`network_mode: "none"`) computing physical interferometric metrics from visibility tables, calibration tables, and restored/residual/model CASA images.
- **Capability Arms**:
  - `00_none`: bare CASA `agent-base` container (zero skills, zero MCP sidecar).
  - `01_skills_raw`: unmodified `radio-analyst` skill guides (`ms_*` tool names retained), zero MCP sidecar.
  - `01_skills_casa`: dataset-blind CASA-native translation of the skills (`0` `ms_*` references), zero MCP sidecar.
  - `10_tools`: `mcp-sidecar` (`61` MCP tools), zero skills.
  - `11_full`: `mcp-sidecar` + `radio-analyst` skills.
  - `11_orchestrated` (end-to-end tasks): `mcp-sidecar` + `radio-analyst` skills + stage subagents (`inspect` -> `precal` -> `calibrate` -> `image`).
- **Benchmark Suites**:
  - **Suite S (Synthetic VLA D-Config Continuum Mosaic)**: `s1_inspect`, `s1_precal`, `s1_calibrate`, `s1_image`, `s2_e2e_synth`.
  - **Suite R (Real VLA 3C391 C-Band 7-Pointing Mosaic, `spw0`)**: `r1_3c391_inspect`, `r1_3c391_precal`, `r1_3c391_calibrate`, `r1_3c391_image`, `r2_3c391_e2e`.

> Note: Task prompt files (`task_specs/*/instruction.md`) and internal design/session markdown documents are versioned in a separate documentation repository and staged into `task_specs/` prior to running `build-tasks`.

## Common Commands

```bash
# Verify rootless Podman socket, Compose v2 plugin, and compose stack teardown
pixi run podman-check
pixi run podman-smoke-compose
pixi run podman-clean

# Build all 4 container images + 61-tool offline isolation smoke check
pixi run build-images
pixi run build-verifier

# Generate Suite S synthetic MS datasets and Suite R 3C391 stage checkpoints
pixi run build-synth
pixi run build-checkpoints

# Export raw and CASA-native skill trees and compile all 52 Harbor task variants
pixi run export-skills
pixi run build-tasks

# Lint, format, unit tests, and Harbor task lint
pixi run check
pixi run test-unit
pixi run harbor-lint

# Run non-LLM Harbor oracle verification gates (0 LLM tokens)
pixi run oracle-synth
pixi run oracle-3c391

# Post-run 2x2 factorial contrasts, cluster bootstrap CIs, token pricing, and failure taxonomy
pixi run analyze <harbor_job_dir>
```

## Running on the PATh cluster

Branch `chtc-ep-runner`. Jobs start from `ap1.facility.path-cc.io`.

### 1. Keys (private)

Keys live only on `ap1`, in your home folder. Never put a key in this repo, a `.toml` file, a job file, or `/path-facility`.

```bash
mkdir -p -m 700 ~/.radio-bench
(umask 077; read -rsp "Key: " k; printf %s "$k" > ~/.radio-bench/nrp.key)
```

Repeat for each server. The file name comes from the model's `api_key_env`:

| Server | Key file | `api_key_env` |
|---|---|---|
| NRP | `nrp.key` | `NRP_API_KEY` |
| Jetstream | `jetstream.key` | `JETSTREAM_API_KEY` |
| TACC | `tacc.key` | `TACC_API_KEY` |

`ls -l ~/.radio-bench` should show `-rw-------` for every key. In the folder you submit from, make a link, not a copy: `ln -s ~/.radio-bench/nrp.key nrp.key`. HTCondor encrypts the key while sending it. The job reads it, deletes its copy, and keeps it away from the model.

### 2. Config files

| File | In git? | What goes in it |
|---|---|---|
| `bench.toml` | yes | Users (`[chtc.users.<name>]`, storage folder), packs, container version (`image_commit`) |
| `bench.local.toml` | no | Your settings, at least the lines below |
| `configs/models.toml` | yes | Models: server address, key name, memory size |
| `models.local.toml` | no | Your own model changes, if any |

Smallest `bench.local.toml` (use your own user name from `bench.toml`):

```toml
[chtc]
chtc_user = "krishna"
```

Your containers are read from your own storage folder, so build them once with `render-build-sub` (step 3). After any container change, rebuild and set `image_commit` to the commit you built from. The scripts stop if they do not match.

### 3. Run

```bash
B="pixi run python scripts/chtc/chtc_bundle.py"
$B render-build-sub --pack ra_7bbee6c --out build.sub        # containers, about 3 minutes
$B pack <task_dir> --out-dir <run_dir>                       # task files; tests_bundle has the answers
$B render-agent-sub --task-dir <task_dir> --model nrp_qwen3 --runs 6 --out <run_dir>/nrp_qwen3.sub
```

Name each job file after its model. Copy the job files, `scripts/chtc/run_ep_agent.py` and `task_bundle.tar.gz` to one folder in your home on `ap1`. Do not copy `tests_bundle.tar.gz` there by hand. Link the key and run `condor_submit nrp_qwen3.sub`. Each run saves its own `agent_result_<cluster>_<process>.tar.gz`. Then grade with `render-verifier-sub --handoff-osdf-url <file>` and collect with `import`.

### 4. Runs per model

For `s1_inspect__11_full`. Request limits are per person, from the NRP fair use page (last updated 2026-11-12). "Fits text limit" is our estimate: all open requests together should use at most 35% of the model's memory, and one request reached 52,808 tokens in job `1392143`.

| Model | Server | Request limit | Fits text limit | Runs |
|---|---|---|---|---|
| `nrp_glm5` | NRP | 2 | 6 | 2 |
| `nrp_deepseek_v4_flash` | NRP | 16 | 6 | 6 |
| `nrp_minimax` | NRP | 8 | 6 | 6 |
| `nrp_qwen3` | NRP | 16 | 6 | 6 |
| `jetstream_muse_glimmer` | Jetstream | none listed | none listed | 6 |
| `jetstream_qwen_3_8_27b` | Jetstream | none listed | none listed | 6 |
| `tejas_minimax_m3` | TACC | unknown | unknown | 6 |

NRP also allows at most 48,000 output tokens per minute per key and model. Bigger tasks send more text, so work the numbers out again. Models with no `pricing` in `configs/models.toml` show a cost of 0, which means not priced, not free. Do not go over NRP's limits: other people share those servers.

### 5. 3C391 starting data

The 3C391 tasks start from three Measurement Sets. raw is the NRAO tutorial download as is. The other two are built on the cluster by one job: `scripts/chtc/g3c391_checkpoints/make_ckpt.sub` (rebuilt from the ad of job `1393206`, 2026-12-04) runs `make_ckpt.sh`, which fetches the raw MS from NRAO, runs the CASA 5.4.0 guide calibration as written (`variant.py same`, no antenna positions), and builds post_precal and post_calibrate with `data_builders/build_3c391_guide_checkpoints.py`.

To run it: copy `make_ckpt.sub`, `make_ckpt.sh`, `variant.py`, the builder and the guide text to one folder on `ap1`, then `condor_submit make_ckpt.sub`. The guide text is the page source of the casaguides.nrao.edu page "VLA Continuum Tutorial 3C391-CASA5.4.0", saved as `VLA_Continuum_Tutorial_3C391-CASA5.4.0.txt` (sha256 `e95d5581e64360239b98e434e232e3d9649630d49eed96884a148091253febde`); it is not in this repo. The container and output paths in `make_ckpt.sub` are in Preshanth's OSDF space: change them to your own `osdf_root` (`bench.toml`), and build the verifier container yourself (`render-build-sub`, section 3) if you cannot read his. The submit file has no `log` line, as the original job had none; add one if you want it (it must be in your home on `ap1`).

| Starting point | Used by | File the runs use | sha256 |
|---|---|---|---|
| raw | inspect, precal, e2e | `3c391_ctm_mosaic_10s_spw0.ms.tgz` (NRAO) | `9152b1ce8603a3b0ffd50ce3d3c57f53a82e6fde89fd6a4b5fa4f8c7d8481910` |
| post_precal | calibrate | `g3c391_post_precal_v2.tar.zst` | `ffd6dcec9aa50b46fc777c41ead8b1d5c9e049330af31487b87da2908c0728f2` |
| post_calibrate | image | `g3c391_post_calibrate_v3.tar.zst` | `2451b9d367603a971c95cc2899f81ef4cba4e226cf0f6225ff873303975d5fc8` |

Known bug, not yet fixed: the job's `post_calibrate` (written as `_v2`) is broken (SPECTRAL_WINDOW, DATA_DESCRIPTION and POLARIZATION have 0 rows), because the row counts were still in `table.lock` files when `make_ckpt.sh` deleted them; the builder's `shutil.copytree` has the same problem. Rerunning the job therefore does not reproduce v3. v3 was made by hand, and that step is not scripted: copy the split MS with its locks, open each subtable read-write, add and remove one row so CASA rewrites `table.dat`. Use the v3 file on OSDF. The same notes and scripts are in the private Hugging Face dataset `skunkworks-ra/radio-bench`.

## Repository Layout

- `images/`: Containerfiles (`agent-base`, `mcp-sidecar`, `verifier`), `serve_mcp_sidecar.py`, and `build_images.sh`.
- `data_builders/`: Synthetic VLA visibility simulator (`build_synthetic_suite.py`) and 3C391 checkpoint builder (`build_3c391_checkpoints.py`).
- `task_specs/`: Per-task `spec.toml`, non-LLM reference `solve.py`, and isolated `verify.py`.
- `src/radio_bench/`:
  - `podman_env.py`, `smoke_containers.py`: Podman socket, compose teardown smoke checks, and leak cleanup.
  - `export_skills.py`, `build_tasks.py`: Skill tree exporter and Harbor `0.25.0` task/job compiler.
  - `grading/`: Physical verifiers (`inspect_metrics.py`, `precal_metrics.py`, `cal_metrics.py`, `image_metrics.py`).
  - `analysis/`: Post-run collector, pricing, two-stage cluster bootstrap 2x2 contrasts, failure taxonomy, diagnostics, and CLI.
- `jobs/`: Harbor `0.25.0` job configs (`oracle_synth.yaml`, `oracle_3c391.yaml`, and Suite S / Suite R ablation configs).
- `tests/`: Unit, isolation, simulator, container smoke, verifier, and factorial analysis test suites.

## License

GNU General Public License v3.0 -- see `LICENSE`.
