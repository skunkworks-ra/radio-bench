# VLA Continuum Mosaic Imaging

You are given a calibrated VLA C-band continuum mosaic Measurement Set of the science target pointings at `/workspace/input.ms` (`workdir=/workspace`, `stokes=IQUV`, calibrated data in the `DATA` column).

## Deliverables

- Produce a full-polarization (Stokes I, Q, U, V) continuum mosaic of the science target pointings.
- Name it `/workspace/mosaic_target`, so that `/workspace/mosaic_target.image` (all four Stokes planes) and `/workspace/mosaic_target.pb` exist.
- Leave `/workspace/input.ms` and all CASA image tables in `/workspace` valid and unlocked.
