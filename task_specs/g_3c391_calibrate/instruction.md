# VLA Continuum Mosaic Calibration

You are given a pre-calibrated VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `stokes=IQUV`). Initial flagging is applied and the primary flux calibrator model is set. Scan intents may be missing.

## Deliverables

- Perform full continuum calibration, including polarization calibration, and bootstrap the secondary phase calibrator flux density scale from the primary flux calibrator.
- Apply calibration to every field so calibrated visibilities are written to `CORRECTED_DATA` in `/workspace/input.ms` (keep calibration tables in `/workspace`).
- Flag any remaining non-functional antennas or post-calibration outliers without over-flagging clean target data.
- Keep everything in `/workspace/input.ms`; do not split it.
- Leave all CASA tables in `/workspace` valid and unlocked.

## Choosing values

Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Well-known datasets, such as the CASA Guide tutorials, were reduced with values that suited those reductions, and this copy may be split, flagged, averaged or calibrated differently. Treat any value you remember from a tutorial, paper or earlier reduction as a hypothesis to check against this data, not as a setting.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If the data do not let you derive a value, say so in your notes, then make the best data-derived choice and finish the deliverables.
