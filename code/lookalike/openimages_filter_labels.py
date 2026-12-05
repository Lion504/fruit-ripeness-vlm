import sys, csv
# usage: openimages_filter_labels.py KIND OUT.csv [MIN_CONFIDENCE] ; reads the label csv (with header) from stdin
kind, out = sys.argv[1], sys.argv[2]
TARGET = {"/m/0cyhj_","/m/09k_b","/m/0hqkz","/m/0jg57","/m/0dj6p","/m/061_f","/m/0jwn_","/m/0fldg","/m/07fbm7","/m/015x4r","/m/027pcv",
"/m/01b4k8","/m/01mt0b","/m/0fnfy","/m/0fp5h","/m/013v4j","/m/042664","/m/0f8sw","/m/09qdd","/m/01jy1_","/m/0l7hb","/m/016zpp","/m/01r1wt","/m/0g4fr","/m/06lqtp","/m/04bv1"}
EXCL = {"/m/014j1m","/m/07j87","/m/09qck","/m/08b4g7","/m/09y4sj","/m/013xk6"}
THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
rd = csv.reader(sys.stdin)
hdr = next(rd)
w = csv.writer(open(out,"w",newline=""))
w.writerow(hdr)
li = hdr.index("LabelName")
ci = hdr.index("Confidence") if "Confidence" in hdr else None
n=0
for r in rd:
    if r[li] in TARGET or r[li] in EXCL:
        if ci is not None:
            try:
                if float(r[ci]) < THR: continue   # drop negatives / low-confidence
            except: pass
        w.writerow(r); n+=1
print(kind, n, file=sys.stderr)
