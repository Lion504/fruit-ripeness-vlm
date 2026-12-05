#!/bin/bash
# usage: PACKEAT_TRAIN_DIR=<folder for the 16 parts> packeat_download_train.sh
# afterwards: md5sum of each part against the Zenodo record 16901178, then `cat train.zip.0* > train.zip`
cd "${PACKEAT_TRAIN_DIR:?set PACKEAT_TRAIN_DIR}"
dl() { f=$1; for t in 1 2 3 4 5 6 7 8; do curl -sS -L -C - --retry 3 -o $f "https://zenodo.org/api/records/16901178/files/$f/content" && break; sleep 5; done; }
export -f dl
printf "train.zip.%03d\n" $(seq 1 16) | xargs -P 16 -I{} bash -c "dl {}"
echo done > DL_DONE
