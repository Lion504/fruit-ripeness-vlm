#!/bin/bash
# usage: PACKEAT_DIR=<folder with part0..part5 and part0.range..part5.range> packeat_join_test_parts.sh
# part<i>.range holds "first_byte last_byte" of the ranged download of part<i> (the ranged downloads themselves were started by hand)
cd "${PACKEAT_DIR:?set PACKEAT_DIR}"
while true; do
  ok=1
  for i in 0 1 2 3 4 5; do read a b < part$i.range; [ "$(stat -c %s part$i)" -eq $((b-a+1)) ] || ok=0; done
  [ $ok = 1 ] && break; sleep 15
done
sleep 3; pgrep -f "files/test.zip/content" >/dev/null && sleep 5
for i in 0 1 2 3 4 5; do cat part$i >> test.zip; done
md5sum test.zip > test.zip.md5sum; echo done > DL_DONE
