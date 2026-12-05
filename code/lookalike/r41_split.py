"""Round 41: rebuild the Packeat TRAIN 85/15 sample split exactly as packeat_select_train.py did
(same seed, same order), check it against work_train/sel.json, and list ALL non-spoiled, non-for_cropping
images of the weak classes (train and val samples). usage: r41_split.py META_CSV SEL_JSON OUT_JSON"""
import sys, csv, json, random, collections
meta, selp, out = sys.argv[1], sys.argv[2], sys.argv[3]
# ---- verbatim from packeat_select_train.py (split part) ----
random.seed(4242)
rows = [r for r in csv.DictReader(open(meta)) if r["subset"] == "train"]
ok = [r for r in rows if r["for_cropping"] != "1" and r["spoiled"] != "1"]
G = {"orange": [("orange", None)], "tangerine": [("tangerine", None)], "lemon": [("lemon", None)], "lime": [("lime", None)], "pomelo": [("pomelo", None)],
 "pear": [("pear", None)], "nectarine": [("nectarine", None)], "apricot": [("apricot", None)], "plum": [("plum", None)], "mango": [("mango", None)],
 "pomegranate": [("pomegranate", None)], "pepper_red": [("pepper", "sweet_red")], "pepper_green": [("pepper", "sweet_green")],
 "pepper_yellow": [("pepper", "sweet_yellow")], "pepper_elongated": [("pepper", "sweet_elonged")], "cucumber": [("cucumber", None)],
 "zucchini": [("zucchini", None)], "onion_purple": [("onion", "purple")], "potato": [("potato", None)], "melon": [("melon", None)],
 "grapefruit": [("grapefruit", None)]}
POS = {"apple": "apple", "tomato": "tomato", "banana": "banana"}
def match(r, spec): return r["species"] == spec[0] and (spec[1] is None or r["variety"] == spec[1])
cls_rows = collections.OrderedDict()
for g, specs in G.items(): cls_rows[g] = ("none", [r for r in ok if any(match(r, s) for s in specs)])
for f in POS: cls_rows[f] = (f, [r for r in ok if r["species"] == f])
split = {}; info = {}
for g, (exp, rs) in cls_rows.items():
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs: by[r["variety"]][r["layout_id"]].append(r)
    info[g] = by
for g, by in info.items():
    for v, smp in by.items():
        ids = sorted(smp); random.shuffle(ids)
        nval = round(len(ids) * 0.15) if len(ids) >= 6 else 0
        for i, s in enumerate(ids):
            if s not in split: split[s] = "val" if i < nval else "train"
# ---- end verbatim ----
sel = json.load(open(selp))
bad = [s for s in sel if split.get(s["sample_id"]) != s["split"]]
print("sel.json rows", len(sel), "split mismatches", len(bad), file=sys.stderr)
assert not bad
WEAK = ["nectarine", "plum", "lime", "pepper_red", "apricot", "pear", "tangerine", "tomato", "apple"]
pool = []
for g in WEAK:
    exp = cls_rows[g][0]
    for r in cls_rows[g][1]:
        pool.append(dict(group=g, expected=exp, split=split[r["layout_id"]], sample_id=r["layout_id"], path_in_zip=r["variety_image_path"],
                         species=r["species"], variety=r["variety"]))
json.dump(pool, open(out, "w"))
c = collections.Counter((p["group"], p["split"]) for p in pool); sm = collections.defaultdict(set)
for p in pool: sm[(p["group"], p["split"])].add(p["sample_id"])
for k in sorted(c): print(k, c[k], "images", len(sm[k]), "samples", file=sys.stderr)
print("pool", len(pool), file=sys.stderr)
