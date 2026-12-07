#!/bin/bash
# Cluster job: guide calibration without antenna positions, then the 3C391 task starting points.
set -euo pipefail
TOP=$PWD; export HOME=$TOP MPLCONFIGDIR=$TOP
T=3c391_ctm_mosaic_10s_spw0.ms.tgz; G=VLA_Continuum_Tutorial_3C391-CASA5.4.0.txt
sha256sum $T; mkdir -p same out small
tar xzf $T --no-same-owner -C same
sed "s#/work/#$TOP/#" variant.py > same/variant_job.py
(cd same && python -u variant_job.py same) > small/guide_cal.log 2>&1 || { tail -40 small/guide_cal.log; exit 1; }
tail -2 small/guide_cal.log
python -u build_3c391_guide_checkpoints.py $TOP/ckpt $TOP/same $TOP/$T $TOP/$G > small/ckpt.log 2>&1 || { tail -40 small/ckpt.log; exit 1; }
tail -1 small/ckpt.log
for s in post_precal post_calibrate; do
  find ckpt/$s -name table.lock -delete
  tar -C ckpt/$s -cf - input.ms | zstd -T8 -3 -q -o out/g3c391_$s.tar.zst
done
cp ckpt/post_precal/steps_run.txt same/fluxscale_result.json small/
(cd out && sha256sum g3c391_*.tar.zst) > small/sha256.txt
tar -C same -czf small/guide_caltables.tar.gz $(for t in B0 D1 D2 fluxscale1 G0 G0all G1 K0 Kcross X1; do echo 3c391_ctm_mosaic_10s_spw0.$t; done)
tar -cf out/ckpt_small.tar small
ls -l out; cat small/sha256.txt
echo CKPT_OK
