# End-to-End VLA Continuum Mosaic Reduction

You are given a raw, uncalibrated VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `online_flags=none`, `stokes=IQUV`). No external online flag file is provided.

## Deliverables

Carry out a complete end-to-end full-polarization continuum reduction in `/workspace`:
- Scan intents may be missing. You may set them correctly, or keep track of each field's role yourself.
- Flag corrupted data across calibrators and science targets without over-flagging clean visibilities.
- Set the primary flux calibrator model visibilities.
- Before solving gain or polarization calibration, measure the reference antenna, calibrator SNR/intervals, and polarization calibrator conditions (parallactic angle coverage, leakage vs position-angle roles) from `/workspace/input.ms` rather than assuming roles from memory.
- Solve and apply full continuum calibration, including polarization calibration, to every field in `/workspace/input.ms` (`CORRECTED_DATA`). Write all flags, model visibilities, and `CORRECTED_DATA` in place to `/workspace/input.ms` (auxiliary helper MS files such as `calibrators.ms` and a split target MS for imaging are permitted).
- Produce a full-polarization (Stokes I, Q, U, V) continuum mosaic of the science target pointings named `/workspace/mosaic_target`, so that `/workspace/mosaic_target.image` (all four Stokes planes) and `/workspace/mosaic_target.pb` exist.
- Leave all CASA tables and images in `/workspace` valid and unlocked.

## Choosing values

Treat this Measurement Set as an unseen, modified observation whose antenna status, field roles, channel edges, and flagging may differ from any published reduction. Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Any value you remember from a tutorial, paper, or earlier reduction is presumed wrong for this dataset unless a measurement or tool output on this Measurement Set confirms it.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If two constraints appear to conflict on a sub-step, do not loop in reasoning: pick the closest valid tool or command, run it, inspect the output, and finish the deliverables.
