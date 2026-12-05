#!/bin/bash
# Round 41 hard-example mining: serve the round 40 epoch 5, round 33 epoch 4 and round 39 epoch 6 add-ons (the set used for
# the round 40 test) with llama-server and score the round 40 add-on (id 0) on every mining row.
# env: LOOKALIKE_ROOT, PY (default python3), LLAMA_SERVER (path to llama-server), BASE_GGUF, MMPROJ_GGUF,
#      ADDON_R40 (round 40 epoch 5 .gguf), ADDON_R33 (round 33 epoch 4 .gguf), ADDON_R39 (round 39 epoch 6 .gguf)
# usage: r41_mine.sh [ROWS_JSONL [OUT_JSONL]]
R=${LOOKALIKE_ROOT:?set LOOKALIKE_ROOT}; PY=${PY:-python3}
PORT=8093; W=$R/data/new/lookalike/r41_work; ROWS=${1:-$W/r41_mine_rows.jsonl}; OUT=${2:-$W/r41_mine_results.jsonl}
HERE="$(cd "$(dirname "$0")" && pwd)"
ss -ltn | grep -q ":$PORT " && { echo "port $PORT busy"; exit 1; }
L=$ADDON_R40,$ADDON_R33,$ADDON_R39
echo "$L" > $W/r41_adapters.txt; sha256sum ${L//,/ } >> $W/r41_adapters.txt
$LLAMA_SERVER -m $BASE_GGUF --mmproj $MMPROJ_GGUF --lora $L --lora-init-without-apply --jinja -c 8192 -ngl 99 -np 1 --host 127.0.0.1 --port $PORT > $W/r41_server.log 2>&1 &
SP=$!
until curl -sf 127.0.0.1:$PORT/health > /dev/null; do sleep 2; kill -0 $SP 2>/dev/null || { echo server died; tail -20 $W/r41_server.log; exit 1; }; done
curl -s -X POST 127.0.0.1:$PORT/lora-adapters -H "Content-Type: application/json" -d '[{"id":0,"scale":0},{"id":1,"scale":0},{"id":2,"scale":0}]'; echo
$PY $HERE/r41_score_rows.py $ROWS $OUT http://127.0.0.1:$PORT/v1 3 0
RC=$?
kill $SP; wait $SP 2>/dev/null
echo "MINE DONE rc=$RC"
