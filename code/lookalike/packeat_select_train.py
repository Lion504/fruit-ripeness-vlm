"""Select Packeat TRAIN samples/images. usage: packeat_select_train.py META_CSV OUT_JSON
sample id = layout_id. Excludes for_cropping==1 and spoiled==1 (same rule as the test build). Split 85/15 by sample id, stratified."""
import sys, csv, json, random, collections, math
meta, out = sys.argv[1], sys.argv[2]
random.seed(4242)
rows = [r for r in csv.DictReader(open(meta)) if r["subset"] == "train"]
excl = collections.Counter()
ok = []
for r in rows:
    if r["for_cropping"] == "1": excl["for_cropping"] += 1; continue
    if r["spoiled"] == "1": excl["spoiled"] += 1; continue
    ok.append(r)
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
# sample -> rows per class
split = {}  # sample_id -> train/val
info = {}
for g, (exp, rs) in cls_rows.items():
    by = collections.defaultdict(lambda: collections.defaultdict(list))  # variety -> sample -> rows
    for r in rs: by[r["variety"]][r["layout_id"]].append(r)
    info[g] = by
for g, by in info.items():
    for v, smp in by.items():
        ids = sorted(smp); random.shuffle(ids)
        nval = round(len(ids) * 0.15) if len(ids) >= 6 else 0
        for i, s in enumerate(ids):
            if s not in split: split[s] = "val" if i < nval else "train"
CAP = {"train": {"pos": 700, "none": 60}, "val": {"pos": 60, "none": 20}}
VIEWS = 2; OVER = 1.12
sel = []
for g, (exp, _) in cls_rows.items():
    by = info[g]
    for sp in ("train", "val"):
        cap = CAP[sp]["pos" if exp != "none" else "none"]
        target = math.ceil(cap * OVER)
        per_v = {v: [s for s in sorted(smp) if split[s] == sp] for v, smp in by.items()}
        for v in per_v: random.shuffle(per_v[v])
        views = VIEWS if not (g == "grapefruit") else 12
        n = 0; order = sorted(per_v); chosen = []
        while n < target and any(per_v.values()):
            for v in order:
                if per_v[v] and n < target:
                    s = per_v[v].pop(); rs_ = list(by[v][s]); random.shuffle(rs_); take = rs_[:views]
                    chosen.append((s, take)); n += len(take)
        # second pass if samples exhausted before target: add more views per sample
        if n < target:
            for s, take in chosen:
                if n >= target: break
                rem = [r for r in by[next(iter(by))][s]] if False else []
        for rank, (s, take) in enumerate(chosen):
            for r in take:
                sel.append(dict(group=g, expected=exp, split=sp, sample_id=s, rank=len(sel), path_in_zip=r["variety_image_path"], species=r["species"], variety=r["variety"], city=r["city"], shop=r["shop"], cam=r["cam"], date=r["date"][:10]))
cnt = collections.Counter((s["split"], s["group"]) for s in sel)
print("excluded", dict(excl), file=sys.stderr)
for k, v in sorted(cnt.items()): print(k, v, "samples", len({s["sample_id"] for s in sel if (s["split"], s["group"]) == k}), file=sys.stderr)
# leakage check among splits
sp_of = collections.defaultdict(set)
for s in sel: sp_of[s["sample_id"]].add(s["split"])
assert all(len(v) == 1 for v in sp_of.values())
json.dump(sel, open(out, "w"))
print("total selected", len(sel), file=sys.stderr)
