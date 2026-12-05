import sys, csv, random, collections, json
d = sys.argv[1]
random.seed(7)
NAMES = {"/m/0cyhj_":"orange","/m/09k_b":"lemon","/m/0hqkz":"grapefruit","/m/0jg57":"bell_pepper","/m/0dj6p":"peach","/m/061_f":"pear","/m/0jwn_":"pomegranate",
"/m/0fldg":"mango","/m/07fbm7":"strawberry","/m/015x4r":"cucumber","/m/027pcv":"zucchini","/m/01b4k8":"mandarin_orange","/m/01mt0b":"lime","/m/0fnfy":"apricot",
"/m/0fp5h":"plum","/m/013v4j":"persimmon","/m/042664":"persimmon","/m/0f8sw":"cherry","/m/09qdd":"plantain","/m/01jy1_":"tangerine","/m/0l7hb":"clementine",
"/m/016zpp":"guava","/m/01r1wt":"quince","/m/0g4fr":"papaya","/m/06lqtp":"cherry","/m/04bv1":"kumquat"}
EXCL = {"/m/014j1m","/m/07j87","/m/09qck","/m/08b4g7","/m/09y4sj","/m/013xk6"}
lab = collections.defaultdict(set); excl = set()
for r in csv.DictReader(open(d+"/labels_human.csv")):
    if r["LabelName"] in EXCL: excl.add(r["ImageID"])
    else: lab[r["ImageID"]].add(NAMES[r["LabelName"]])
bbx = set(); bbox_cls = collections.defaultdict(set)
good_box = collections.defaultdict(set)
for r in csv.DictReader(open(d+"/labels_bbox.csv")):
    if r["LabelName"] in EXCL: excl.add(r["ImageID"])
    elif r["IsDepiction"] == "0" and r["IsGroupOf"] == "0" and (float(r["XMax"])-float(r["XMin"]))*(float(r["YMax"])-float(r["YMin"])) >= 0.08:
        good_box[r["ImageID"]].add(NAMES[r["LabelName"]])
st = collections.Counter(); 
for i, s in lab.items():
    for c in s: st[c] += 1
print("candidate images per class (human-verified, before exclusion):", dict(st), file=sys.stderr)
print("excluded (carry apple/tomato/banana/cherry-tomato/plum-tomato):", len([i for i in lab if i in excl]), file=sys.stderr)
cand = {i: s for i, s in lab.items() if i not in excl}
st2 = collections.Counter(c for s in cand.values() for c in s)
print("after exclusion:", dict(st2), file=sys.stderr)

rows = []
for c in st2:
    ids = [i for i, s in cand.items() if c in s]
    ids.sort(key=lambda i: (c not in good_box.get(i, ()), len(cand[i]), random.random()))
    for k, i in enumerate(ids): rows.append((i, c, k, int(c in good_box.get(i, ())), "|".join(sorted(cand[i]))))
with open(d+"/cand_rank.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ImageID","cls","rank","has_box","all_labels"]); w.writerows(rows)
print("pairs", len(rows), file=sys.stderr)
