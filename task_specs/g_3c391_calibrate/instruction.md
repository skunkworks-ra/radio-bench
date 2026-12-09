# VLA Continuum Mosaic Calibration

You are given a pre-calibrated VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `stokes=IQUV`). Initial flagging is applied and the primary flux calibrator model is set. Scan intents may be missing.

## Deliverables

- Before solving gain or polarization calibration, measure the reference antenna, calibrator SNR/intervals, and polarization calibrator conditions (parallactic angle coverage, leakage vs position-angle roles) from `/workspace/input.ms` rather than assuming roles from memory.
- Perform full continuum calibration, including polarization calibration, and bootstrap the secondary phase calibrator flux density scale from the primary flux calibrator.
- Apply calibration to every field so calibrated visibilities are written to `CORRECTED_DATA` in `/workspace/input.ms` (keep calibration tables in `/workspace`).
- Flag any remaining non-functional antennas or post-calibration outliers without over-flagging clean target data.
- Write all calibration flags and `CORRECTED_DATA` in place to `/workspace/input.ms` (do not replace `/workspace/input.ms` with a split subset). Auxiliary helper MS files written alongside `/workspace/input.ms` are permitted.
- Leave all CASA tables in `/workspace` valid and unlocked.

## Choosing values

Treat this Measurement Set as an unseen, modified observation whose antenna status, field roles, channel edges, and flagging may differ from any published reduction. Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Any value you remember from a tutorial, paper, or earlier reduction is presumed wrong for this dataset unless a measurement or tool output on this Measurement Set confirms it.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If two constraints appear to conflict on a sub-step, do not loop in reasoning: pick the closest valid tool or command, run it, inspect the output, and finish the deliverables.
