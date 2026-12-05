"""Score the fruit-naming add-on on a look-alike list (jsonl: path, expected, cls, source).
Used for the v1.0.0 and v1.0.1 answers on the Packeat test (one add-on loaded on the server as id 0, max_tokens 30, which
is enough for those two add-ons; the v1.1.0 add-on needs 64, see code/eval/round41/).
usage: packeat_score.py ENDPOINT LIST.jsonl OUT_DIR      env: LOOKALIKE_ROOT (relative paths in LIST are read from there)"""
import collections, json, os, sys
from pathlib import Path
R = Path(os.environ["LOOKALIKE_ROOT"])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_tune"))
from v6_common import PASS1_FORMAT, PASS1_PROMPT, PASS1_USER, ask, b64_of
assert "a produce scanner" in PASS1_PROMPT
ep, lst, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(lst)]
res = []
with open(out/"results.jsonl", "w") as f:
    for r in rows:
        p = r["path"] if r["path"].startswith("/") else str(R/r["path"])
        raw, ms, _ = ask(ep, PASS1_PROMPT, PASS1_USER, PASS1_FORMAT, b64_of(p), lora=[{"id": 0, "scale": 1.0}], max_tokens=30, temperature=0.0)
        d = dict(r, pred=json.loads(raw)["produce"]); f.write(json.dumps(d)+"\n"); res.append(d)
by = collections.defaultdict(collections.Counter)
for d in res: by[(d["expected"], d["cls"])][d["pred"]] += 1
print("expected|class|n|right|answers")
tot = collections.Counter()
for (e, c), cnt in sorted(by.items()):
    n = sum(cnt.values()); ok = cnt[e] + (cnt["unclear"] if e == "none" else 0)
    tot[(e == "none", "n")] += n; tot[(e == "none", "ok")] += ok
    print(f"{e}|{c}|{n}|{ok}|{dict(cnt)}")
print("look-alikes rejected (none/unclear):", tot[(True,"ok")], "of", tot[(True,"n")])
print("controls named right:", tot[(False,"ok")], "of", tot[(False,"n")])
