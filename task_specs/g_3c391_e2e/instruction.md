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

## Choosing values

Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Well-known datasets, such as the CASA Guide tutorials, were reduced with values that suited those reductions, and this copy may be split, flagged, averaged or calibrated differently. Treat any value you remember from a tutorial, paper or earlier reduction as a hypothesis to check against this data, not as a setting.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If the data do not let you derive a value, say so in your notes, then make the best data-derived choice and finish the deliverables.
