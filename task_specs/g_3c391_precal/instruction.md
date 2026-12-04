# VLA Continuum Mosaic Pre-Calibration

You are given a raw VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `online_flags=none`, `stokes=IQUV`). No external online flag file is provided.

## Deliverables

- Scan intents in `/workspace/input.ms` may be missing. You may set them correctly, or keep track of each field's role yourself.
- Flag deterministic and statistical data corruption on the calibrators and science targets without over-flagging clean visibilities.
- Set the primary flux calibrator model visibilities.
- Keep everything in `/workspace/input.ms`; do not split it.
- Leave `/workspace/input.ms` valid and unlocked.
