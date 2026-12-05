"""Round 41: fruit-naming answers (pass 1 only) of several add-ons loaded on one server.
usage: r41_score.py MODE OUT_DIR ENDPOINT N_ADAPTERS NAME=ID [NAME=ID ...]
MODE val : p1_val_v7 (groups p1_val_r29, parsa_val300, banana_val_new), val_lookalike (769), val_packeat_r41 (1,228),
           val_cut_r41 (1,140)
MODE test: test_packeat (2,316), Fruits-360 studio (30 evenly spaced photos per class, 31 classes), the two-pass test
           photo lists (2,210 fruit photos + 91 negatives, same lists as code/eval/two_pass_v7.py), the round 39 non-fruit
           test (300) and, if EXTRA_PHOTO is set, one extra photo (set "extra_photo"; not published).
env:   LOOKALIKE_ROOT (folder holding data/new/lookalike/ and data/p1_val/), NEGATIVES_JSON and NEGATIVES_ROOTS (os.pathsep
       separated search folders) as for two_pass_v7.py, TEST_LISTS_DIR, NEG_R39_TEST_JSON (list file of the 300 non-fruit
       test photos), EXTRA_PHOTO (optional)
Every request goes through v6_common.ask (cache_prompt false) and lists ALL loaded add-ons (scale 1 for the one
scored, 0 for the rest); temperature 0, max_tokens 64 (the pass limit I use in practice; round 41 rescore). Writes OUT_DIR/rows.json and OUT_DIR/results_<NAME>.jsonl
(one row per photo in rows.json order, resumable). Right answer: pred == expected, or expected none and pred unclear."""
import json, os, sys
from pathlib import Path

R = Path(os.environ["LOOKALIKE_ROOT"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qwen_tune"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v6_common import PASS1_FORMAT, PASS1_PROMPT, PASS1_USER, ask, b64_of  # noqa: E402

assert "a produce scanner" in PASS1_PROMPT


def absp(p):
    return p if p.startswith("/") else str(R / p)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def val_rows():
    rows = []
    for m in json.load(open(R / "data/p1_val/p1_val_v7.json")):
        exp = m.get("expected_produce") or {"unsupported": "none", "unclear": "unclear"}[m["expected_status"]]
        rows.append(dict(set=m["group"], path=m["path"], expected=exp, cls=m.get("expected_ripeness") or ""))
    for name in ("val_lookalike", "val_packeat_r41", "val_cut_r41"):
        for d in jl(R / f"data/new/lookalike/{name}.jsonl"):
            rows.append(dict(set=name, path=absp(d["path"]), expected=d["expected"], cls=d["cls"]))
    return rows


def test_rows_all():
    from two_pass_v7 import test_rows
    rows = [dict(set="test_packeat", path=absp(d["path"]), expected=d["expected"], cls=d["cls"])
            for d in jl(R / "data/new/lookalike/test_packeat.jsonl")]
    root = R / "data/new/fruits360/repo/Test"
    CONTROL = {"Apple Red 1": "apple", "Apple Granny Smith 1": "apple", "Apple Golden 1": "apple",
               "Tomato 1": "tomato", "Tomato Cherry Red 1": "tomato", "Tomato Yellow 1": "tomato",
               "Banana 1": "banana", "Banana Red 1": "banana"}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(d.glob("*.jpg"))
        pick = [files[round(i * (len(files) - 1) / 29)] for i in range(30)] if len(files) >= 30 else files
        rows += [dict(set="studio", path=str(p), expected=CONTROL.get(d.name, "none"), cls=d.name) for p in pick]
    tr, missing = test_rows(os.environ["NEGATIVES_JSON"], os.environ["NEGATIVES_ROOTS"].split(os.pathsep))
    assert not missing, missing
    rows += [dict(set=r["set"], path=r["path"], expected=r["fruit"], cls=r.get("label") or "") for r in tr]
    for m in json.load(open(os.environ["NEG_R39_TEST_JSON"])):
        rows.append(dict(set="neg_r39_test", path=m["path"], expected="none", cls=m["category"]))
    if os.environ.get("EXTRA_PHOTO"):
        rows.append(dict(set="extra_photo", path=os.environ["EXTRA_PHOTO"], expected="none", cls=""))
    return rows


mode, out, ep, n_ad = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
ads = {a.split("=")[0]: int(a.split("=")[1]) for a in sys.argv[5:]}
out.mkdir(parents=True, exist_ok=True)
rows = val_rows() if mode == "val" else test_rows_all()
# the two-pass negatives list repeats 10 paths (as in two_pass_v7.py); results are aligned to rows by position
json.dump(rows, open(out / "rows.json", "w"))
from collections import Counter  # noqa: E402
print("photos", len(rows), dict(Counter(r["set"] for r in rows)), flush=True)
for name, lid in ads.items():
    lora = [{"id": k, "scale": 1.0 if k == lid else 0.0} for k in range(n_ad)]
    fn = out / f"results_{name}.jsonl"
    prev = [json.loads(l) for l in open(fn)] if fn.exists() else []
    assert all((p["set"], p["path"]) == (r["set"], r["path"]) for p, r in zip(prev, rows))
    f = open(fn, "a")
    for i, r in enumerate(rows):
        if i < len(prev):
            continue
        d = dict(r)
        try:
            raw, ms, _ = ask(ep, PASS1_PROMPT, PASS1_USER, PASS1_FORMAT, b64_of(r["path"]), lora=lora,
                             max_tokens=64, temperature=0.0)
            d["pred"], d["ms"] = json.loads(raw)["produce"], ms
        except Exception as e:  # noqa: BLE001
            d["pred"], d["err"] = None, repr(e)[:120]
        d["right"] = d["pred"] == r["expected"] or (r["expected"] == "none" and d["pred"] == "unclear")
        f.write(json.dumps(d) + "\n"); f.flush()
        if (i + 1) % 500 == 0:
            print(name, i + 1, "/", len(rows), flush=True)
    f.close()
    print(name, "done", flush=True)
