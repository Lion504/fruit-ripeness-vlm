"""Extract the selected Packeat-train images, remove near-duplicates, write packeat_train_pos.csv, packeat_train_none.csv,
val_packeat.jsonl and packeat_train_counts.txt.  usage: packeat_build_train.py PROJECT_ROOT"""
import sys, os, json, csv, zipfile, collections
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]); L = R / "data/new/lookalike"; W = L / "work_train"; D = L / "packeat_train"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dhash import h as dh
from multiprocessing import Pool
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def dist(q, arr): return LUT[(arr ^ np.uint64(q)).view(np.uint8).reshape(-1, 8)].sum(1)
def hx(p): return dh(p)[1]
CAP = {"train": {"pos": 700, "none": 60}, "val": {"pos": 60, "none": 20}}
if __name__ == "__main__":
    sel = json.load(open(W / "sel.json"))
    z = zipfile.ZipFile(D / "train.zip"); names = set(z.namelist())
    for s in sel:
        m = s["path_in_zip"].replace("varieties_classification_dataset/train/", "train/train/", 1); assert m in names, m
        d = D / "img" / s["split"] / s["group"]; d.mkdir(parents=True, exist_ok=True)
        s["path"] = str(d / (s["sample_id"] + "_" + os.path.basename(s["path_in_zip"])))
        if not os.path.exists(s["path"]): open(s["path"], "wb").write(z.read(m))
    print("extracted", len(sel), file=sys.stderr)
    test_ids = set()
    for ids in json.load(open(L / "packeat/packeat_sample_ids.json")).values(): test_ids |= set(map(str, ids))
    for l in open(L / "test_packeat.jsonl"):
        if l.strip(): test_ids.add(str(json.loads(l)["sample_id"]))
    ov = {s["sample_id"] for s in sel} & test_ids
    print("train sample ids equal to test ids:", len(ov), file=sys.stderr)
    sel = [s for s in sel if s["sample_id"] not in test_ids]
    with Pool(16) as p: H = p.map(hx, [s["path"] for s in sel], chunksize=32)
    st = collections.Counter()
    keep = []
    for s, h in zip(sel, H):
        if h == "ERR": st["unreadable"] += 1; continue
        s["hash"] = int(h, 16); keep.append(s)
    def load(f): return np.array([int(l.split("\t")[0], 16) for l in open(f) if not l.startswith("ERR")], dtype=np.uint64)
    pk = load(W / "pk_test_hash.tsv"); ex = load(W / "exist_hash.tsv")
    k2 = []
    for s in keep:
        if (dist(s["hash"], pk) <= 4).any(): st["vs_packeat_test_" + s["split"]] += 1; continue
        if (dist(s["hash"], ex) <= 4).any(): st["vs_benchmark_tests_" + s["split"]] += 1; continue
        k2.append(s)
    final = []; seen = {"val": [], "train": []}
    for sp in ("val", "train"):  # val first so train drops anything close to val
        for s in k2:
            if s["split"] != sp: continue
            if sp == "train" and seen["val"] and (dist(s["hash"], np.array(seen["val"], dtype=np.uint64)) <= 4).any(): st["train_vs_val"] += 1; continue
            if seen[sp] and (dist(s["hash"], np.array(seen[sp], dtype=np.uint64)) <= 2).any(): st["within_" + sp + "(<=2 bits)"] += 1; continue
            seen[sp].append(s["hash"]); final.append(s)
    cnt = collections.Counter(); out = []
    for s in sorted(final, key=lambda s: s["rank"]):
        kind = "none" if s["expected"] == "none" else "pos"; key = (s["split"], s["group"])
        if cnt[key] >= CAP[s["split"]][kind]: st["trim_to_cap"] += 1; continue
        cnt[key] += 1; out.append(s)
    rel = lambda p: str(Path(p).relative_to(R))
    with open(L / "packeat_train_pos.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label"])
        for s in out:
            if s["split"] == "train" and s["expected"] != "none": w.writerow([s["path"], s["expected"]])
    with open(L / "packeat_train_none.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label"])
        for s in out:
            if s["split"] == "train" and s["expected"] == "none": w.writerow([s["path"], "none"])
    with open(L / "val_packeat.jsonl", "w") as f:
        for s in out:
            if s["split"] == "val": f.write(json.dumps(dict(path=rel(s["path"]), expected=s["expected"], cls=s["group"], source="packeat_train_val", licence="CC BY 4.0", sample_id=s["sample_id"], species=s["species"], variety=s["variety"])) + "\n")
    lines = ["drops: " + json.dumps(dict(st))]
    for lst, f_ in (("packeat_train_pos.csv", lambda s: s["split"] == "train" and s["expected"] != "none"), ("packeat_train_none.csv", lambda s: s["split"] == "train" and s["expected"] == "none"), ("val_packeat.jsonl", lambda s: s["split"] == "val")):
        sub = [s for s in out if f_(s)]
        lines.append("%s: %d images, %d distinct samples" % (lst, len(sub), len({s["sample_id"] for s in sub})))
        c = collections.Counter(s["group"] for s in sub); ss = collections.defaultdict(set)
        for s in sub: ss[s["group"]].add(s["sample_id"])
        for g in sorted(c): lines.append("  %s: %d images / %d samples" % (g, c[g], len(ss[g])))
    open(L / "packeat_train_counts.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
