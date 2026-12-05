"""List every benchmark test photo path (banana / apple / tomato test splits and the extra test lists), one per line.
usage: list_benchmark_test_photos.py OUT_TXT      env: TEST_LISTS_DIR (folder with the *.jsonl test lists, see code/eval/two_pass_v7.py),
the training-data variables of code/qwen_tune/paths.py"""
import sys, os, json, glob, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_tune"))
import score_stage_v6 as s
out = set()
for f in glob.glob(os.path.join(os.environ["TEST_LISTS_DIR"], "*.jsonl")):
    for l in open(f):
        if l.strip(): out.add(json.loads(l)["path"])
n1 = len(out)
for fr in ("banana", "apple", "tomato"):
    for r in s.rows_for(fr, "test"): out.add(r[0])
print("r31", n1, "total", len(out), file=sys.stderr)
open(sys.argv[1], "w").write("\n".join(sorted(out)) + "\n")
