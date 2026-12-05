"""Round 41 step 1: drop pool images whose sample id is a Packeat test id or that are near-duplicates (dHash <= 4) of any
test photo; write the hard-example mining rows (TRAIN-split only): pool train images + the Packeat-train, Open Images
and iNaturalist rows of pass1_extra_r40b.csv. usage: r41_mine_rows.py"""
import os
import json, csv, os, collections
from pathlib import Path
import numpy as np
R = Path(os.environ["LOOKALIKE_ROOT"]); L = R / "data/new/lookalike"; W = L / "r41_work"
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def dist(q, arr): return LUT[(arr ^ np.uint64(q)).view(np.uint8).reshape(-1, 8)].sum(1)
pool = json.load(open(W / "r41_pool_x.json"))
test_ids = set()
for ids in json.load(open(L / "packeat/packeat_sample_ids.json")).values(): test_ids |= set(map(str, ids))
for l in open(L / "test_packeat.jsonl"):
    if l.strip(): test_ids.add(str(json.loads(l)["sample_id"]))
TH = np.array([int(l.split("\t")[0], 16) for l in open(W / "r41_test_hash.tsv") if not l.startswith("ERR")], dtype=np.uint64)
st = collections.Counter(); keep = []
for s in pool:
    if s["hash"] == "ERR": st["unreadable"] += 1; continue
    if s["sample_id"] in test_ids: st["sample_id_is_test_id_" + s["split"]] += 1; continue
    if (dist(int(s["hash"], 16), TH) <= 4).any(): st["near_dup_test_%s_%s" % (s["split"], s["group"])] += 1; continue
    keep.append(s)
json.dump(keep, open(W / "r41_pool_clean.json", "w"))
print("pool", len(pool), "kept", len(keep), dict(st))
# r40b rows
r40b = list(csv.DictReader(open(L / "pass1_extra_r40b.csv")))
def src(p):
    for k in ("packeat_train", "openimages", "inaturalist", "fruitnet", "fruits360", "parsavictor"):
        if "/" + k in p: return k
    return "other"
inr40 = {}  # (group, basename) -> r40b path for Packeat train rows
rows = []
for r in r40b:
    s = src(r["path"])
    if s == "packeat_train":
        g = Path(r["path"]).parent.name; inr40[(g, Path(r["path"]).name)] = r["path"]
    if s in ("packeat_train", "openimages", "inaturalist"):
        rows.append(dict(path=r["path"], expected=r["label"], cls=Path(r["path"]).parent.name, source=s + "_r40b", in_r40b=True))
seen = {r["path"] for r in rows}
n_pool = 0
for s in keep:
    if s["split"] != "train": continue
    k = (s["group"], Path(s["path"]).name)
    if k in inr40: continue  # already scored through its r40b row
    rows.append(dict(path=s["train_path"], expected=s["expected"], cls=s["group"], source="packeat_train_r41", sample_id=s["sample_id"], in_r40b=False)); n_pool += 1
assert len({r["path"] for r in rows}) == len(rows)
with open(W / "r41_mine_rows.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
json.dump({"%s|%s" % k: v for k, v in inr40.items()}, open(W / "r41_inr40b.json", "w"))
print("mine rows", len(rows), collections.Counter(r["source"] for r in rows), "new pool train rows", n_pool)
