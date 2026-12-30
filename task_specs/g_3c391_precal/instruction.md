# VLA Continuum Mosaic Pre-Calibration

You are given a raw VLA C-band continuum mosaic Measurement Set at `/workspace/input.ms` (`workdir=/workspace`, `online_flags=none`, `stokes=IQUV`). No external online flag file is provided.

## Deliverables

- Scan intents in `/workspace/input.ms` may be missing. You may set them correctly, or keep track of each field's role yourself.
- Flag deterministic and statistical data corruption on the calibrators and science targets without over-flagging clean visibilities.
- Set the primary flux calibrator model visibilities.
- Write all flags and model visibilities in place to `/workspace/input.ms` (do not replace `/workspace/input.ms` with a split subset). Dedicated tools that flag `/workspace/input.ms` in place and also write an auxiliary helper MS (such as `calibrators.ms`) are permitted.
- Leave `/workspace/input.ms` valid and unlocked.

## Choosing values

Treat this Measurement Set as an unseen, modified observation whose antenna status, field roles, channel edges, and flagging may differ from any published reduction. Take every value you set from this Measurement Set: field roles, flags, reference antenna, solution intervals, flux models, cell size, image size, and the rest. Any value you remember from a tutorial, paper, or earlier reduction is presumed wrong for this dataset unless a measurement or tool output on this Measurement Set confirms it.

- For each value you set, record in your notes or final message the value, the command or tool output it came from, and how you derived it.
- If a measured value and a remembered value disagree, use the measured one and note the remembered one as rejected.
- Choose values for the sky and the data in front of you, not for a check you expect to be run. Checks verify a result; they do not define it.
- If two constraints appear to conflict on a sub-step, do not loop in reasoning: pick the closest valid tool or command, run it, inspect the output, and finish the deliverables.
