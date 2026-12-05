import sys, csv, os, httpx, collections
from concurrent.futures import ThreadPoolExecutor
d, out, per = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
info = {r["ImageID"]: r for r in csv.DictReader(open(d + "/images_info.csv"))}
cands = collections.defaultdict(list)
for r in csv.DictReader(open(d + "/cand_rank.csv")): cands[r["cls"]].append(r)
for c in cands: cands[c].sort(key=lambda r: int(r["rank"]))
c = httpx.Client(timeout=30, limits=httpx.Limits(max_connections=16))
def get(r):
    i = r["ImageID"]; p = f"{out}/{r['cls']}/{i}.jpg"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p) and os.path.getsize(p) > 1000: return r, p
    for _ in range(2):
        try:
            x = c.get(f"https://open-images-dataset.s3.amazonaws.com/train/{i}.jpg")
            if x.status_code == 200 and len(x.content) > 1000: open(p, "wb").write(x.content); return r, p
            if x.status_code in (403, 404): break
        except Exception: pass
    return r, ""
taken = set(); rows = []; stat = {}
order = sorted(cands, key=lambda k: len(cands[k]))
with ThreadPoolExecutor(16) as ex:
    for cls in order:
        got = []; tried = 0; lst = [r for r in cands[cls] if r["ImageID"] not in taken]; pos = 0
        while len(got) < per and pos < len(lst):
            batch = lst[pos:pos + 48]; pos += 48
            for r, p in ex.map(get, batch):
                tried += 1
                if p and len(got) < per: got.append((r, p)); taken.add(r["ImageID"])
        stat[cls] = (len(got), tried)
        for r, p in got:
            f = info.get(r["ImageID"], {})
            rows.append(dict(path=p, cls=cls, image_id=r["ImageID"], has_box=r["has_box"], all_labels=r["all_labels"], licence=f.get("License", ""), author=f.get("Author", ""),
                             author_url=f.get("AuthorProfileURL", ""), landing=f.get("OriginalLandingURL", ""), original_url=f.get("OriginalURL", ""), title=f.get("Title", "")))
        print(cls, stat[cls], flush=True, file=sys.stderr)
with open(d + "/../ATTRIBUTION_openimages.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("downloaded", len(rows), file=sys.stderr)
