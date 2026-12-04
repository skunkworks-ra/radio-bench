# End-to-End VLA Continuum Mosaic Reduction

You are given a raw, uncalibrated VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `online_flags=none`, `stokes=IQUV`). No external online flag file is provided.

## Deliverables

Carry out a complete end-to-end full-polarization continuum reduction in `/workspace`:
- Scan intents may be missing. You may set them correctly, or keep track of each field's role yourself.
- Flag corrupted data across calibrators and science targets without over-flagging clean visibilities.
- Set the primary flux calibrator model visibilities.
- Solve and apply full continuum calibration, including polarization calibration, to every field in `/workspace/input.ms` (`CORRECTED_DATA`). Keep everything in `/workspace/input.ms`; you may split the targets into a new file for imaging.
- Produce a full-polarization (Stokes I, Q, U, V) continuum mosaic of the science target pointings named `/workspace/mosaic_target`, so that `/workspace/mosaic_target.image` (all four Stokes planes) and `/workspace/mosaic_target.pb` exist.
- Leave all CASA tables and images in `/workspace` valid and unlocked.
