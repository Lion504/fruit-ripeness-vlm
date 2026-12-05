#!/bin/bash
# Round 41 step 2: join the 16 Packeat train parts, extract the pool images, make 1024 px copies, dHash them.
# env: LOOKALIKE_ROOT (project folder), PY (python, default python3)
set -e
R=${LOOKALIKE_ROOT:?set LOOKALIKE_ROOT}; PY=${PY:-python3}
L=$R/data/new/lookalike; W=$L/r41_work; Z=$W/train_r41_tmp.zip
cat $L/packeat_train/train.zip.0{01..16} > $Z
ls -l $Z
cd "$(dirname "$0")"
$PY -I r41_extract.py $R $Z $W/r41_pool.json $W/r41_pool_x.json
rm -f $Z
echo EXTRACT DONE
