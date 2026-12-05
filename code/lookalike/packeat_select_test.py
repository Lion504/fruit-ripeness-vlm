import sys, csv, random, zipfile, os, json, collections
meta, zpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
random.seed(11)
allrows = [r for r in csv.DictReader(open(meta)) if r["subset"] == "test" and r["for_cropping"] == "0"]
rows = [r for r in allrows if r["spoiled"] == "0"]
G = {  # group -> list of (species, variety or None)
 "orange": [("orange", None)], "tangerine": [("tangerine", None)], "lemon": [("lemon", None)], "lime": [("lime", None)], "pomelo": [("pomelo", None)],
 "pear": [("pear", None)], "nectarine": [("nectarine", None)], "apricot": [("apricot", None)], "plum": [("plum", None)], "mango": [("mango", None)],
 "pomegranate": [("pomegranate", None)], "pepper_red": [("pepper", "sweet_red")], "pepper_green": [("pepper", "sweet_green")],
 "pepper_yellow": [("pepper", "sweet_yellow")], "pepper_elongated": [("pepper", "sweet_elonged")], "cucumber": [("cucumber", None)],
 "zucchini": [("zucchini", None)], "onion_purple": [("onion", "purple")], "potato": [("potato", None)], "melon": [("melon", None)],
 "avocado": [("avocado", None)], "kiwi": [("kiwi", None)],
}
CTRL = {"apple": "apple", "tomato": "tomato", "banana": "banana"}
TARGET = int(sys.argv[4]) if len(sys.argv) > 4 else 100
def match(r, spec): return r["species"] == spec[0] and (spec[1] is None or r["variety"] == spec[1])
sel = []; used = collections.defaultdict(list)
def pick(name, subset_rows, expected):
    lay = collections.defaultdict(list)
    for r in subset_rows: lay[r["layout_id"]].append(r)
    # stratify by variety: round robin over varieties
    byv = collections.defaultdict(list)
    for l, rs in lay.items(): byv[rs[0]["variety"]].append(l)
    for v in byv: random.shuffle(byv[v])
    n = 0; order = list(byv); chosen = []
    while n < TARGET and any(byv.values()):
        for v in order:
            if byv[v] and n < TARGET:
                l = byv[v].pop(); chosen.append(l); n += len(lay[l])
    if n < TARGET and subset_rows:  # clean pool too small: top up with spoiled-flagged views of the same species
        sp = set(r["species"] for r in subset_rows); vs = set(r["variety"] for r in subset_rows)
        extra = [r for r in allrows if r["spoiled"] == "1" and r["species"] in sp and r["variety"] in vs and r["layout_id"] not in lay]
        l2 = collections.defaultdict(list)
        for r in extra: l2[r["layout_id"]].append(r)
        ids = list(l2); random.shuffle(ids)
        for l in ids:
            if n >= TARGET: break
            lay[l] = l2[l]; chosen.append(l); n += len(l2[l])
    for l in chosen:
        for r in lay[l]: sel.append(dict(group=name, expected=expected, sample_id=l, path_in_zip=r["variety_image_path"], species=r["species"], variety=r["variety"],
                                          packed=r["packed"], city=r["city"], shop=r["shop"], cam=r["cam"], date=r["date"][:10]))
        used[name].append(l)
for g, specs in G.items():
    if g in ("avocado", "kiwi"): continue
    pick(g, [r for r in rows if any(match(r, s) for s in specs)], "none")
for sp, ex in CTRL.items():
    pick("ctrl_" + sp, [r for r in rows if r["species"] == sp], ex)
z = zipfile.ZipFile(zpath); names = {i.filename: i for i in z.infolist()}
for s_ in sel: s_["zip_member"] = s_["path_in_zip"].replace("varieties_classification_dataset/test/", "test/test/", 1)
miss = [s["path_in_zip"] for s in sel if s["zip_member"] not in names]
print("selected", len(sel), "missing in zip", len(miss), miss[:3], file=sys.stderr)
os.makedirs(out, exist_ok=True)
for s in sel:
    if s["path_in_zip"] in miss: continue
    d = f"{out}/{s['group']}"; os.makedirs(d, exist_ok=True)
    p = f"{d}/{s['sample_id']}_{os.path.basename(s['path_in_zip'])}"
    s["path"] = p
    open(p, "wb").write(z.read(s["zip_member"]))
sel = [s for s in sel if s.get("path")]
with open(out + "/../packeat_selected.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
json.dump({k: v for k, v in used.items()}, open(out + "/../packeat_sample_ids.json", "w"), indent=1)
c = collections.Counter(s["group"] for s in sel); print(dict(c), file=sys.stderr)
