"""Round 41: every known test photo path: the round 40 test rows (Packeat test, Fruits-360 studio picks, the two-pass test
lists, the round 39 non-fruit test and one extra photo), all Fruits-360 Test folders, the benchmark and Packeat test path
lists in data/new/lookalike/work_train, and the extra test lists.
usage: r41_test_photo_list.py OUT_TXT
env:   LOOKALIKE_ROOT, TEST_LISTS_DIR, ROUND40_TEST_ROWS (rows.json of the round 40 test run: a list of objects with "path")"""
import os
import sys, json, glob
from pathlib import Path
R = Path(os.environ["LOOKALIKE_ROOT"]); out = set()
out |= {r["path"] for r in json.load(open(os.environ["ROUND40_TEST_ROWS"]))}
out |= {str(p) for p in (R / "data/new/fruits360/repo/Test").rglob("*") if p.is_file()}
for f in ("exist_paths.txt", "pk_test_paths.txt"):
    out |= {l.strip() for l in open(R / "data/new/lookalike/work_train" / f) if l.strip()}
for f in glob.glob(os.path.join(os.environ["TEST_LISTS_DIR"], "*.jsonl")):
    out |= {json.loads(l)["path"] for l in open(f) if l.strip()}
for l in open(R / "data/new/lookalike/test_packeat.jsonl"):
    if l.strip():
        p = json.loads(l)["path"]; out.add(p if p.startswith("/") else str(R / p))
print("test paths", len(out), file=sys.stderr)
open(sys.argv[1], "w").write("\n".join(sorted(out)) + "\n")
