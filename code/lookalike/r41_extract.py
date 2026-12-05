"""Round 41: extract the weak-class pool images from the joined Packeat train.zip, make 1024 px copies, dHash all.
usage: r41_extract.py PROJECT_ROOT ZIP POOL_JSON OUT_JSON"""
import sys, os, json, zipfile, collections
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
R = Path(sys.argv[1]); zp, poolp, outp = sys.argv[2], sys.argv[3], sys.argv[4]
L = R / "data/new/lookalike"; IMG = L / "r41_packeat"; RES = L / "r41_resized"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dhash import h as dh
def resize(p):
    try:
        im = Image.open(p); w, h = im.size
        if max(w, h) <= 1024: return p, p, w, h
        s = 1024 / max(w, h); im = im.convert("RGB").resize((round(w * s), round(h * s)), Image.LANCZOS)
        q = RES / Path(p).relative_to(R / "data"); q.parent.mkdir(parents=True, exist_ok=True)
        if not q.exists(): im.save(q, quality=92)
        return p, str(q), w, h
    except Exception as e:
        return p, "ERR", 0, 0
def hx(p): return dh(p)[1]
if __name__ == "__main__":
    pool = json.load(open(poolp))
    z = zipfile.ZipFile(zp); names = set(z.namelist())
    for i, s in enumerate(pool):
        m = s["path_in_zip"].replace("varieties_classification_dataset/train/", "train/train/", 1); assert m in names, m
        d = IMG / s["split"] / s["group"]; d.mkdir(parents=True, exist_ok=True)
        s["path"] = str(d / (s["sample_id"] + "_" + os.path.basename(s["path_in_zip"])))
        if not os.path.exists(s["path"]):
            data = z.read(m); open(s["path"] + ".part", "wb").write(data); os.rename(s["path"] + ".part", s["path"])
        if (i + 1) % 2000 == 0: print("extracted", i + 1, flush=True)
    paths = [s["path"] for s in pool]
    with Pool(16) as p: rs = p.map(resize, paths, chunksize=32)
    with Pool(16) as p: H = p.map(hx, [r[1] if r[1] != "ERR" else r[0] for r in rs], chunksize=32)
    st = collections.Counter()
    for s, r, h in zip(pool, rs, H):
        s["train_path"] = r[1]; s["orig_size"] = [r[2], r[3]]; s["hash"] = h
        if r[1] == "ERR" or h == "ERR": st["unreadable"] += 1
        elif r[1] != r[0]: st["resized"] += 1
        else: st["kept_size"] += 1
    json.dump(pool, open(outp, "w")); print(dict(st), flush=True)
