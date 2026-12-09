# VLA Continuum Mosaic Imaging

You are given a calibrated VLA C-band continuum mosaic Measurement Set of the science target pointings at `/workspace/input.ms` (`workdir=/workspace`, `stokes=IQUV`, calibrated data in the `DATA` column).

## Deliverables

- Produce a full-polarization (Stokes I, Q, U, V) continuum mosaic of the science target pointings.
- Name it `/workspace/mosaic_target`, so that `/workspace/mosaic_target.image` (all four Stokes planes) and `/workspace/mosaic_target.pb` exist.
- Leave `/workspace/input.ms` and all CASA image tables in `/workspace` valid and unlocked.

## Choosing values

Treat this Measurement Set as an unseen, modified observation whose antenna status, field roles, channel edges, and flagging may differ from any published reduction. Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Any value you remember from a tutorial, paper, or earlier reduction is presumed wrong for this dataset unless a measurement or tool output on this Measurement Set confirms it.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If two constraints appear to conflict on a sub-step, do not loop in reasoning: pick the closest valid tool or command, run it, inspect the output, and finish the deliverables.
