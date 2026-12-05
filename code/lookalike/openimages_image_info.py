import sys, csv
ids = {r["ImageID"] for r in csv.DictReader(open(sys.argv[1]))}
rd = csv.reader(sys.stdin); hdr = next(rd)
w = csv.writer(open(sys.argv[2], "w", newline="")); w.writerow(hdr)
ii = hdr.index("ImageID"); n = 0
for r in rd:
    if r[ii] in ids: w.writerow(r); n += 1
print("info rows", n, file=sys.stderr)
