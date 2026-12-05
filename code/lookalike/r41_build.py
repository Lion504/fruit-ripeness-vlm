"""Round 41 step 3: hard examples -> pass1_extra_r41.csv, val_packeat_r41.jsonl, val_cut_r41.jsonl, r41_counts.txt.
Train additions come only from TRAIN-split Packeat samples; val additions only from VAL-split samples / val photos.
Near-duplicate checks (64-bit dHash): <= 4 bits vs every known test photo, val vs train (val kept, train dropped,
except a val image close to an EXISTING r40b train row is dropped from val), <= 2 bits within a split.
usage: r41_build.py   env: LOOKALIKE_ROOT; also needs R/data/p1_val/p1_val_v7.json (the fruit-naming validation list, not published)"""
import os
import json, csv, random, collections, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
R = Path(os.environ["LOOKALIKE_ROOT"]); L = R / "data/new/lookalike"; W = L / "r41_work"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dhash import h as dh  # noqa: E402
LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def near(q, arr, k):
    if len(arr) == 0: return False
    return bool((LUT[(np.asarray(arr, dtype=np.uint64) ^ np.uint64(q)).view(np.uint8).reshape(-1, 8)].sum(1) <= k).any())
def hashes(paths):
    with Pool(16) as p: return dict(p.map(dh, paths, chunksize=32))
def absp(p): return p if p.startswith("/") else str(R / p)
WEAK7 = ["nectarine", "plum", "lime", "pepper_red", "apricot", "pear", "tangerine"]
CAPS = {**{g: 200 for g in WEAK7}, "tomato": 300, "apple": 150}
VALCAP = 80
rng = random.Random(41)
st = collections.Counter(); out = []
if __name__ == "__main__":
    TH = np.array([int(l.split("\t")[0], 16) for l in open(W / "r41_test_hash.tsv") if not l.startswith("ERR")], dtype=np.uint64)
    pool = json.load(open(W / "r41_pool_clean.json"))
    for s in pool: s["h"] = int(s["hash"], 16)
    inr40 = json.load(open(W / "r41_inr40b.json"))
    r40b = list(csv.DictReader(open(L / "pass1_extra_r40b.csv")))
    res = [json.loads(l) for l in open(W / "r41_mine_results.jsonl")]
    rows_n = sum(1 for l in open(W / "r41_mine_rows.jsonl") if l.strip())
    assert len(res) == rows_n, (len(res), rows_n)
    errs = [r for r in res if r["pred"] is None]
    # ---------- hard examples ----------
    def kind(r):
        if r["expected"] == "none": return "none_called_" + r["pred"]
        return "fruit_called_none" if r["pred"] in ("none", "unclear") else "fruit_called_other_fruit"
    hard = [dict(r, kind=kind(r)) for r in res if r["pred"] is not None and not r["right"]]
    with open(W / "r41_hard_examples.jsonl", "w") as f:
        for r in hard: f.write(json.dumps(r) + "\n")
    hard_paths = {r["path"] for r in hard}
    # ---------- hashes of existing train rows and val material ----------
    r40b_paths = [r["path"] for r in r40b]
    val_old = [json.loads(l) for l in open(L / "val_packeat.jsonl") if l.strip()]
    vlook = [json.loads(l) for l in open(L / "val_lookalike.jsonl") if l.strip()]
    p1val = json.load(open(R / "data/p1_val/p1_val_v7.json"))
    vcut = [json.loads(l) for l in open(W / "r41_val_cut_all.jsonl") if l.strip()]
    other_val_paths = [absp(d["path"]) for d in val_old + vlook] + [m["path"] for m in p1val]
    H = hashes(sorted(set(r40b_paths + other_val_paths + [d["src_path"] for d in vcut])))
    st["hash_errors_existing"] = sum(1 for v in H.values() if v == "ERR")
    hx = lambda p: int(H[p], 16) if H.get(p, "ERR") != "ERR" else None
    r40b_h = [hx(p) for p in r40b_paths if hx(p) is not None]
    # ---------- 4a: val additions (val-split samples only) ----------
    old_keys = {(d["cls"], Path(d["path"]).name) for d in val_old}
    val_new = []; val_h = [hx(p) for p in other_val_paths if hx(p) is not None]
    vstat = collections.Counter()
    for g in WEAK7 + ["tomato", "apple"]:
        cand = [s for s in pool if s["split"] == "val" and s["group"] == g and (g, Path(s["path"]).name) not in old_keys]
        by = collections.defaultdict(list)
        for s in cand: by[s["sample_id"]].append(s)
        ids = sorted(by); rng.shuffle(ids)
        for i in ids: rng.shuffle(by[i])
        n = 0
        while n < VALCAP and any(by[i] for i in ids):
            for i in ids:
                if n >= VALCAP or not by[i]: continue
                s = by[i].pop()
                if near(s["h"], r40b_h, 4): st["val_new_vs_r40b_train_dropped"] += 1; continue
                if near(s["h"], val_h, 2): st["val_new_within_val(<=2)_dropped"] += 1; continue
                val_h.append(s["h"]); val_new.append(s); n += 1; vstat[g] += 1
    with open(L / "val_packeat_r41.jsonl", "w") as f:
        for d in val_old: f.write(json.dumps(d) + "\n")
        for s in val_new:
            f.write(json.dumps(dict(path=str(Path(s["path"]).relative_to(R)), expected=s["expected"], cls=s["group"], source="packeat_train_val_r41",
                                    licence="CC BY 4.0", sample_id=s["sample_id"], species=s["species"], variety=s["variety"])) + "\n")
    # ---------- 4b: val cut (sources checked vs test) ----------
    vc_keep = []
    for d in vcut:
        h = hx(d["src_path"])
        if h is None: st["val_cut_unreadable"] += 1; continue
        if near(h, TH, 4): st["val_cut_src_vs_test_dropped_" + d["cls"]] += 1; continue
        if near(h, r40b_h, 4): st["val_cut_src_vs_r40b_train_dropped_" + d["cls"]] += 1; continue
        d["h"] = h; vc_keep.append(d)
    all_val_h = val_h + [d["h"] for d in vc_keep]
    # ---------- 3: train additions ----------
    train_h = list(r40b_h); extra = []; estat = collections.Counter(); ehard = collections.Counter()
    for g in WEAK7 + ["tomato", "apple"]:
        cand = [s for s in pool if s["split"] == "train" and s["group"] == g and "%s|%s" % (g, Path(s["path"]).name) not in inr40]
        hard_c = [s for s in cand if s["train_path"] in hard_paths]; rest = [s for s in cand if s["train_path"] not in hard_paths]
        picked = []
        def try_add(s, tag):
            if near(s["h"], all_val_h, 4): st["train_new_vs_val_dropped"] += 1; return False
            if near(s["h"], train_h, 2): st["train_new_within_train(<=2)_dropped_" + tag] += 1; return False
            train_h.append(s["h"]); picked.append(s); return True
        for s in hard_c:
            if try_add(s, "hard"): ehard[g] += 1
        by = collections.defaultdict(list)
        for s in rest: by[s["sample_id"]].append(s)
        ids = sorted(by); rng.shuffle(ids)
        for i in ids: rng.shuffle(by[i])
        used = collections.Counter(s["sample_id"] for s in picked)
        ids.sort(key=lambda i: used[i])  # samples without a hard pick first
        while len(picked) < CAPS[g] and any(by[i] for i in ids):
            for i in ids:
                if len(picked) >= CAPS[g] or not by[i]: continue
                try_add(by[i].pop(), "fill")
        extra += [(s["train_path"], s["expected"], g, s["sample_id"]) for s in picked]; estat[g] = len(picked)
    # hard examples already in the list (r40b rows) or just added: one more copy each, if still in the list
    in_list = set(r40b_paths) | {p for p, *_ in extra}
    hard_kept = [r for r in hard if r["path"] in in_list]
    st["hard_not_in_list(dropped_by_dup_check)"] = len(hard) - len(hard_kept)
    with open(L / "pass1_extra_r41.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label"])
        for r in r40b: w.writerow([r["path"], r["label"]])
        for p, lab, *_ in extra: w.writerow([p, lab])
        for r in hard_kept: w.writerow([r["path"], r["expected"]])
    with open(L / "val_cut_r41.jsonl", "w") as f:
        for d in vc_keep:
            d = {k: v for k, v in d.items() if k != "h"}; f.write(json.dumps(d) + "\n")
    # ---------- counts ----------
    def src(p):
        for k in ("packeat_train", "r41_resized", "openimages", "inaturalist", "fruitnet", "fruits360", "parsavictor"):
            if "/" + k in p: return "packeat_train" if k == "r41_resized" else k
        return "other"
    final = list(csv.DictReader(open(L / "pass1_extra_r41.csv")))
    lines = ["round 41 data prep (no test photos used; train additions from Packeat TRAIN-split samples only)", "",
             "mining: %d rows scored with r40 ep5 (pass 1), %d errors (no answer)" % (len(res), len(errs)),
             "mined rows by source: " + json.dumps(collections.Counter(r["source"] for r in res)),
             "hard examples: %d" % len(hard)]
    for k, v in sorted(collections.Counter(r["kind"] for r in hard).items()): lines.append("  by type %s: %d" % (k, v))
    for k, v in sorted(collections.Counter((r["cls"], r["kind"]) for r in hard).items()): lines.append("  %s / %s: %d" % (k[0], k[1], v))
    for k, v in sorted(collections.Counter(r["source"] for r in hard).items()): lines.append("  source %s: %d" % (k, v))
    lines.append("error rate per class on Packeat train-split rows (wrong/scored):")
    pk = [r for r in res if r["source"].startswith("packeat")]
    for g in sorted({r["cls"] for r in pk}):
        rr = [r for r in pk if r["cls"] == g]; lines.append("  %s: %d/%d" % (g, sum(1 for r in rr if not r["right"]), len(rr)))
    lines += ["", "pass1_extra_r41.csv: %d rows (r40b %d + new %d + second copies of hard examples %d)" % (len(final), len(r40b), len(extra), len(hard_kept))]
    for k, v in sorted(collections.Counter(r["label"] for r in final).items()): lines.append("  label %s: %d" % (k, v))
    for k, v in sorted(collections.Counter(src(r["path"]) for r in final).items()): lines.append("  source %s: %d" % (k, v))
    for k, v in sorted(collections.Counter((src(r["path"]), r["label"]) for r in final).items()): lines.append("  %s / %s: %d" % (k[0], k[1], v))
    lines.append("new train images per class (hard examples included / total new, distinct samples):")
    for g in WEAK7 + ["tomato", "apple"]:
        lines.append("  %s: %d hard / %d new, %d samples" % (g, ehard[g], estat[g], len({e[3] for e in extra if e[2] == g})))
    lines += ["", "val_packeat_r41.jsonl: %d rows (val_packeat %d + new %d)" % (len(val_old) + len(val_new), len(val_old), len(val_new))]
    for g in WEAK7 + ["tomato", "apple"]:
        lines.append("  %s: +%d images from %d samples" % (g, vstat[g], len({s["sample_id"] for s in val_new if s["group"] == g})))
    lines.append("val_cut_r41.jsonl: %d rows %s" % (len(vc_keep), json.dumps(collections.Counter(d["cls"] for d in vc_keep))))
    lines += ["", "drops / checks: " + json.dumps(dict(st))]
    open(L / "r41_counts.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
