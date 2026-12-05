"""Round 41: cut-off VALIDATION photos (no test photos). For every banana val photo (BANANA_SPLITS split=val) and every
apple / tomato val crop (score_stage_v6.rows_for(fruit, 'val')), move the photo 30-40% past one random frame edge and
fill the uncovered part with a plain colour or a VALIDATION-range background patch (bgpool indices 120-139, the
range data_v5 uses for validation; training uses 0-119, test 140-239). Seeded (41), so the set is fixed.
usage: r41_valcut.py OUT_DIR OUT_JSONL"""
import sys, json, random
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_tune"))
import score_stage_v6 as s  # noqa: E402
from paths import CROPS  # noqa: E402
out_dir, out_jsonl = Path(sys.argv[1]), sys.argv[2]
out_dir.mkdir(parents=True, exist_ok=True)
BGVAL = [str(CROPS / f"{p}_bgpool" / f"bg_{i:04d}.jpg") for p in ("apple", "tomato") for i in range(120, 140)]
assert all(Path(p).is_file() for p in BGVAL)
rng = random.Random(41)
n = 0
with open(out_jsonl, "w") as f:
    for fruit in ("banana", "apple", "tomato"):
        for i, (path, label, src) in enumerate(s.rows_for(fruit, "val")):
            img = Image.open(path).convert("RGB")
            if max(img.size) > 1024:
                k = 1024 / max(img.size); img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
            w, h = img.size
            frac = rng.uniform(0.30, 0.40); side = rng.choice("lrtb")
            dx = {"l": -int(w * frac), "r": int(w * frac)}.get(side, 0)
            dy = {"t": -int(h * frac), "b": int(h * frac)}.get(side, 0)
            if rng.random() < 0.5:
                fill = "plain"; col = tuple(rng.randrange(40, 231) for _ in range(3)); bg = Image.new("RGB", (w, h), col)
            else:
                fill = rng.choice(BGVAL); bg = Image.open(fill).convert("RGB").resize((w, h), Image.BILINEAR)
            bg.paste(img, (dx, dy))
            p = out_dir / fruit / f"{fruit}_{i:04d}_{side}.jpg"; p.parent.mkdir(exist_ok=True)
            bg.save(p, quality=95)
            f.write(json.dumps(dict(path=str(p), expected=fruit, cls=fruit, source="val_cut_" + fruit, src_path=path,
                                    stage=label, side=side, shift=round(frac, 3), fill=fill)) + "\n"); n += 1
print("val_cut", n)
