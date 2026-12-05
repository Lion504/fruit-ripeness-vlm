import sys, os
from multiprocessing import Pool
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
def h(p):
    try:
        im = Image.open(p); im.draft("L", (256, 256)); im = im.convert("L").resize((9, 8), Image.LANCZOS)
        px = list(im.getdata()); v = 0
        for r in range(8):
            for c in range(8):
                v = (v << 1) | (px[r*9+c] > px[r*9+c+1])
        return p, "%016x" % v
    except Exception as e:
        return p, "ERR"
if __name__ == "__main__":
    lst, out = sys.argv[1], sys.argv[2]
    ps = [l.rstrip("\n") for l in open(lst) if l.strip()]
    with Pool(16) as pool, open(out, "w") as f:
        for p, x in pool.imap(h, ps, chunksize=32): f.write(f"{x}\t{p}\n")
