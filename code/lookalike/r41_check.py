"""Round 41: leakage checks on the built lists. usage: r41_check.py"""
import os
import json, csv, collections
from pathlib import Path
R = Path(os.environ["LOOKALIKE_ROOT"]); L = R / "data/new/lookalike"; W = L / "r41_work"
pool = json.load(open(W / "r41_pool_x.json"))
sid = {}
for s in pool: sid[s["train_path"]] = (s["split"], s["sample_id"]); sid[s["path"]] = (s["split"], s["sample_id"])
tr = list(csv.DictReader(open(L / "pass1_extra_r41.csv")))
new = [r for r in tr if "/r41_" in r["path"]]
print("new train rows", len(new), "splits", collections.Counter(sid[r["path"]][0] for r in new))
tr_ids = {sid[r["path"]][1] for r in new}
va = [json.loads(l) for l in open(L / "val_packeat_r41.jsonl")]
va_ids = {d["sample_id"] for d in va}
print("val rows", len(va), "train/val sample-id overlap", len(tr_ids & va_ids))
sel = json.load(open(L / "work_train/sel.json")); old_tr = {s["sample_id"] for s in sel if s["split"] == "train"}
print("val ids among old train ids", len(va_ids & old_tr))
test_ids = set()
for ids in json.load(open(L / "packeat/packeat_sample_ids.json")).values(): test_ids |= set(map(str, ids))
print("overlap with Packeat test ids: train", len(tr_ids & test_ids), "val", len(va_ids & test_ids))
print("missing files", sum(1 for r in tr if not Path(r["path"]).is_file()), sum(1 for d in va if not (R / d["path"]).is_file()),
      sum(1 for l in open(L / "val_cut_r41.jsonl") if not Path(json.loads(l)["path"]).is_file()))
oth = [r["path"] for r in tr if not any(k in r["path"] for k in ("packeat_train", "r41_resized", "openimages", "inaturalist", "fruitnet", "fruits360", "parsavictor"))]
print("other-source examples", collections.Counter(str(Path(p).parent) for p in oth).most_common(3))
c = collections.Counter(r["path"] for r in tr); print("max copies of one path", max(c.values()), "paths with 2 copies", sum(1 for v in c.values() if v == 2))
