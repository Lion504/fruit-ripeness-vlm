"""Build the look-alike training, validation and test lists (train_none.csv, train_studio_positive.csv, val_lookalike.jsonl,
test_packeat.jsonl, counts_summary.txt) under PROJECT_ROOT/data/new/lookalike.
usage: build_lookalike_lists.py PROJECT_ROOT   (paths in the outputs are project-relative)"""
import sys, os, csv, json, re, random, collections
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); L = R / "data/new/lookalike"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dhash import h as dh
from multiprocessing import Pool
from PIL import Image
random.seed(2026)
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def dist(q, arr):  # q: int, arr uint64 array
    x = (arr ^ np.uint64(q)).view(np.uint8).reshape(-1, 8)
    return LUT[x].sum(1)
def rel(p): return str(Path(p).relative_to(R)) if str(p).startswith(str(R)) else str(p)
def probe(p):
    try:
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im: w, hh = im.size; im.load()
        return dh(p)[1], w, hh
    except Exception: return "ERR", 0, 0

items = []  # dicts
def add(**k): items.append(k)
# --- Open Images
pre_drops = collections.Counter()
BOX = {"orange", "lemon", "grapefruit", "bell_pepper", "peach", "pear", "pomegranate", "mango", "strawberry", "cucumber", "zucchini"}
EXCL_M = {"/m/014j1m", "/m/07j87", "/m/09qck", "/m/08b4g7", "/m/09y4sj", "/m/013xk6"}
mach = {r["ImageID"] for r in csv.DictReader(open(L / "openimages/labels_machine.csv")) if r["LabelName"] in EXCL_M}
for r in csv.DictReader(open(L / "ATTRIBUTION_openimages.csv")):
    if r["cls"] == "plantain": pre_drops["oi_plantain_label_dropped_(fried_banana_dishes,_noisy)"] += 1; continue
    if r["cls"] in BOX and r["has_box"] != "1": pre_drops["oi_boxable_class_without_human_box"] += 1; continue
    if r["image_id"] in mach: pre_drops["oi_machine_label_apple_tomato_banana"] += 1; continue
    add(path=str(R / r["path"]), source="openimages", cls=r["cls"], licence="CC BY 2.0" if "by/2.0" in r["licence"] else "UNKNOWN:" + r["licence"],
        attribution=f"{r['author']} ({r['landing']}) via Open Images V7", group="oi:" + r["author_url"], real=1)
# --- iNaturalist
for r in csv.DictReader(open(L / "ATTRIBUTION_inaturalist.csv")):
    add(path=str(R / r["path"]), source="inaturalist", cls=r["cls"], licence={"cc0": "CC0", "cc-by": "CC BY", "cc-by-sa": "CC BY-SA", "cc-by-nc": "CC BY-NC"}[r["licence"].lower()],
        attribution=r["attribution"], group="inat:" + r["user"], real=1)
# --- FruitNet (good folders only); drop augmented-looking copies
PAT = re.compile(r"^(IMG_?\d{8}_?\d{6}|IMG\d{14}|\d{8}_\d{6})")
fn_aug = 0
for cdir in sorted((L / "fruitnet/good").iterdir()):
    seen = {}
    for f in sorted(cdir.glob("*.jpg")):
        stem = f.stem; m = PAT.match(stem)
        base = m.group(1) if m else stem
        plain = (stem == base)
        if base in seen and not plain: fn_aug += 1; continue
        if base in seen and plain:  # plain wins over an earlier derived copy
            items[:] = [i for i in items if i["path"] != seen[base]]; fn_aug += 1
        seen[base] = str(f)
        m2 = re.match(r"^(?:IMG_?)?(\d{8})_?(\d{2})", stem)
        grp = f"fn:{cdir.name}:{m2.group(1)}{m2.group(2)}" if m2 else f"fn:{cdir.name}:" + (re.sub(r"\D", "", stem)[-4:-2] or "x")
        add(path=str(f), source="fruitnet", cls=cdir.name, licence="CC BY 4.0",
            attribution="Meshram & Patil, FruitNet: Indian fruits image dataset with quality, Mendeley Data, doi:10.17632/b6fftwbr2v.3", group=grp, real=1)
# --- Fruits-360 Training
F3 = {"Orange 1": "orange", "Mandarine 1": "mandarin_orange", "Clementine 1": "clementine", "Tangelo 1": "tangelo", "Lemon 1": "lemon", "Limes 1": "lime",
      "Grapefruit Pink 1": "grapefruit", "Peach 1": "peach", "Nectarine 1": "nectarine", "Plum 1": "plum", "Apricot 1": "apricot", "Pear 1": "pear",
      "Quince 1": "quince", "Kaki 1": "persimmon", "Pomegranate 1": "pomegranate", "Pepper Red 1": "bell_pepper_red", "Pepper Green 1": "bell_pepper_green",
      "Pepper Yellow 1": "bell_pepper_yellow", "Mango 1": "mango", "Tamarillo 1": "tamarillo", "Cherry 1": "cherry", "Strawberry 1": "strawberry", "Cucumber 1": "cucumber"}
CTRL = {"Apple Red 1": "apple", "Apple Granny Smith 1": "apple", "Apple Golden 1": "apple", "Tomato 1": "tomato", "Tomato Cherry Red 1": "tomato",
        "Tomato Yellow 1": "tomato", "Banana 1": "banana", "Banana Red 1": "banana"}
F3ATTR = "Fruits-360 (Oltean, Muresan et al.), github.com/fruits-360/fruits-360-100x100 commit bed1c24"
T = R / "data/new/fruits360/repo/Training"
for d, c in list(F3.items()) + [(k, k.replace(" 1", "").lower().replace(" ", "_")) for k in CTRL]:
    for f in sorted((T / d).glob("*.jpg")):
        m = re.search(r"(\d+)_100\.jpg$", f.name)
        add(path=str(f), source="fruits360_train", cls=c, f360dir=d, licence="CC BY-SA 4.0", attribution=F3ATTR,
            group=f"f3:{d}:{int(m.group(1)) // 20 if m else 0}", real=0, control=(d in CTRL), expected=CTRL.get(d, "none"))
print("candidates", collections.Counter(i["source"] for i in items), "fruitnet augmented-looking skipped", fn_aug, file=sys.stderr)
# --- hash all
pk = list(csv.DictReader(open(L / "packeat/packeat_selected.csv")))
for r_ in pk: r_["path"] = str(L / "packeat" / r_["path"])
paths = [i["path"] for i in items]
with Pool(16) as pool:
    res = pool.map(probe, paths, chunksize=32)
    pkres = pool.map(probe, [r["path"] for r in pk], chunksize=32)
for i, (hh, w, hg) in zip(items, res): i["hash"], i["w"], i["h"] = hh, w, hg
bad = [i for i in items if i["hash"] == "ERR"]
items = [i for i in items if i["hash"] != "ERR"]
pk_h = np.array([int(x[0], 16) for x in pkres if x[0] != "ERR"], dtype=np.uint64)
ex_h = np.array([int(l.split("\t")[0], 16) for l in open(L / "work/existing_test_hash.tsv") if not l.startswith("ERR")], dtype=np.uint64)
stats = collections.defaultdict(collections.Counter)
for k_, v_ in pre_drops.items(): stats["openimages"][k_] += v_
stats_open = collections.Counter(i["source"] for i in bad)
# drop near-dups of packeat test, then existing tests
keep = []
for i in items:
    q = int(i["hash"], 16)
    if (dist(q, pk_h) <= 4).any(): stats[i["source"]]["vs_packeat_test"] += 1; continue
    if (dist(q, ex_h) <= 4).any(): stats[i["source"]]["vs_existing_tests"] += 1; continue
    keep.append(i)
items = keep
# within-source dedupe (fruits360 within folder), greedy
def dedupe(lst, key):
    out = []; arrs = collections.defaultdict(list)
    for i in lst:
        k = key(i); q = int(i["hash"], 16)
        a = np.array(arrs[k], dtype=np.uint64)
        if len(a) and (dist(q, a) <= 4).any(): yield_drop.append(i); continue
        arrs[k].append(q); out.append(i)
    return out
yield_drop = []
items.sort(key=lambda i: (i["source"], i["cls"], i["path"]))
items = dedupe(items, lambda i: (i["source"], i.get("f360dir", "")))
for i in yield_drop: stats[i["source"]]["within_source"] += 1
# across sources (priority OI > iNat > FruitNet > F360), real-world sources only against each other and F360 vs all
yield_drop = []
prio = {"openimages": 0, "inaturalist": 1, "fruitnet": 2, "fruits360_train": 3}
items.sort(key=lambda i: (prio[i["source"]], i["path"]))
allh = []; keep = []
for i in items:
    q = int(i["hash"], 16)
    if allh and (dist(q, np.array(allh, dtype=np.uint64)) <= 4).any() and i["source"] != "fruits360_train":
        stats[i["source"]]["across_sources"] += 1; continue
    allh.append(q); keep.append(i)
items = keep
print("drops", {k: dict(v) for k, v in stats.items()}, "unreadable", dict(stats_open), file=sys.stderr)
# --- caps
REAL_CAP, STUDIO_CAP = 300, 60
by_real = collections.defaultdict(lambda: collections.defaultdict(list))
for i in items:
    if i["real"]: by_real[i["cls"]][i["source"]].append(i)
pool = []
for c, srcs in by_real.items():
    for s in srcs.values(): random.shuffle(s)
    order = [s for s in sorted(srcs, key=lambda s: prio[s])]
    got = []
    while len(got) < REAL_CAP and any(srcs[s] for s in order):
        for s in order:
            if srcs[s] and len(got) < REAL_CAP: got.append(srcs[s].pop())
    pool += got
studio = collections.defaultdict(list)
for i in items:
    if not i["real"]: studio[i["f360dir"]].append(i)
for d, lst in studio.items():
    lst.sort(key=lambda i: i["path"]); n = len(lst)
    pool += [lst[round(k * (n - 1) / (STUDIO_CAP - 1))] for k in range(STUDIO_CAP)] if n > STUDIO_CAP else lst
# dedupe pool (evenly spaced picks may repeat)
seen = set(); pool = [i for i in pool if not (i["path"] in seen or seen.add(i["path"]))]
# --- val split by group per (source, cls-or-f360dir)
val = set()
cells = collections.defaultdict(list)
for i in pool: cells[(i["source"], i.get("f360dir", i["cls"]))].append(i)
for k, lst in cells.items():
    g = collections.defaultdict(list)
    for i in lst: g[i["group"]].append(i)
    gl = list(g); random.shuffle(gl); n = len(lst); got = 0
    if len(gl) < 2: continue
    for gg in gl:
        if got >= 0.12 * n: break
        if got + len(g[gg]) <= 0.25 * n: val.update(i["path"] for i in g[gg]); got += len(g[gg])
    if got == 0:  # every group is large: take the smallest one if it is at most half of the cell
        gg = min(gl, key=lambda x: len(g[x]))
        if len(g[gg]) <= 0.5 * n: val.update(i["path"] for i in g[gg])
# --- write
def exp(i): return i.get("expected", "none")
tn = [i for i in pool if exp(i) == "none" and i["path"] not in val]
sp = [i for i in pool if exp(i) != "none" and i["path"] not in val]
vl = [i for i in pool if i["path"] in val]
with open(L / "train_none.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path", "label", "source", "class", "licence", "attribution"])
    for i in tn: w.writerow([rel(i["path"]), "none", i["source"], i["cls"], i["licence"], i["attribution"]])
with open(L / "train_studio_positive.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path", "label", "source", "class"])
    for i in sp: w.writerow([rel(i["path"]), exp(i), i["source"], i["cls"]])
with open(L / "val_lookalike.jsonl", "w") as f:
    for i in vl: f.write(json.dumps(dict(path=rel(i["path"]), expected=exp(i), cls=i["cls"], source=i["source"], licence=i["licence"], group=i["group"])) + "\n")
with open(L / "test_packeat.jsonl", "w") as f:
    for r in pk:
        grp = r["group"]; f.write(json.dumps(dict(path=rel(r["path"]), expected=r["expected"], cls=grp[5:] if grp.startswith("ctrl_") else grp, source="packeat_test",
              licence="CC BY 4.0", sample_id=r["sample_id"], species=r["species"], variety=r["variety"])) + "\n")
# --- counts
out = []
def cnt(title, rows, keyf):
    c = collections.Counter(keyf(r) for r in rows); out.append(f"## {title} (total {len(rows)})")
    for k, v in sorted(c.items()): out.append(f"{k}: {v}")
    out.append("")
cnt("train_none by source", tn, lambda i: i["source"])
cnt("train_none by class", tn, lambda i: i["cls"])
cnt("train_none by class x source", tn, lambda i: f'{i["cls"]} | {i["source"]}')
cnt("train_studio_positive by class", sp, lambda i: f'{i["cls"]} ({i["label"] if "label" in i else exp(i)})')
cnt("val by expected", vl, lambda i: exp(i))
cnt("val by source", vl, lambda i: i["source"])
cnt("val by class", vl, lambda i: f'{i["cls"]} [{exp(i)}]')
pkc = collections.Counter(r["group"] for r in pk); out.append(f"## test_packeat (total {len(pk)}), samples per group")
for g, v in sorted(pkc.items()): out.append(f"{g}: {v} images, {len(set(r['sample_id'] for r in pk if r['group']==g))} samples")
out.append("")
szs = collections.defaultdict(list)
for i in items: szs[i["source"]].append(max(i["w"], i["h"]))
out.append("## longest side (px) per source: min / median / max")
for s, v in szs.items(): v.sort(); out.append(f"{s}: {v[0]} / {v[len(v)//2]} / {v[-1]}")
out.append("")
out.append("## drops: " + json.dumps({k: dict(v) for k, v in stats.items()}) + "; unreadable " + json.dumps(dict(stats_open)) + f"; fruitnet augmented-looking skipped {fn_aug}")
out.append(f"## candidates after all dedupe: {collections.Counter(i['source'] for i in items)}")
(L / "counts_summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
