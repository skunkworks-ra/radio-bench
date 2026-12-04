# VLA Continuum Mosaic Calibration

You are given a pre-calibrated VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `stokes=IQUV`). Initial flagging is applied and the primary flux calibrator model is set. Scan intents may be missing.

## Deliverables

- Perform full continuum calibration, including polarization calibration, and bootstrap the secondary phase calibrator flux density scale from the primary flux calibrator.
- Apply calibration to every field so calibrated visibilities are written to `CORRECTED_DATA` in `/workspace/input.ms` (keep calibration tables in `/workspace`).
- Flag any remaining non-functional antennas or post-calibration outliers without over-flagging clean target data.
- Keep everything in `/workspace/input.ms`; do not split it.
- Leave all CASA tables in `/workspace` valid and unlocked.
