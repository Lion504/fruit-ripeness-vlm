"""Round 41: pass-1 answers of ONE add-on for a list of photos (hard-example mining / sanity checks).
Same call as the round 40 scorer: v6_common.ask (cache_prompt false), exact published PASS1 prompts,
temperature 0, max_tokens 30, every request lists ALL loaded add-ons (scale 1 for the scored one, 0 for the rest).
usage: r41_score_rows.py ROWS_JSONL OUT_JSONL ENDPOINT N_ADAPTERS ID      (rows need path, expected; resumable)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_tune"))
from v6_common import PASS1_FORMAT, PASS1_PROMPT, PASS1_USER, ask, b64_of  # noqa: E402
assert "a produce scanner" in PASS1_PROMPT
rows_p, out, ep, n_ad, lid = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rows = [json.loads(l) for l in open(rows_p) if l.strip()]
lora = [{"id": k, "scale": 1.0 if k == lid else 0.0} for k in range(n_ad)]
prev = [json.loads(l) for l in open(out)] if out.exists() else []
assert all(p["path"] == r["path"] for p, r in zip(prev, rows))
f = open(out, "a")
for i, r in enumerate(rows):
    if i < len(prev): continue
    d = dict(r)
    try:
        raw, ms, _ = ask(ep, PASS1_PROMPT, PASS1_USER, PASS1_FORMAT, b64_of(r["path"]), lora=lora, max_tokens=30, temperature=0.0)
        d["pred"], d["ms"] = json.loads(raw)["produce"], ms
    except Exception as e:  # noqa: BLE001
        d["pred"], d["err"] = None, repr(e)[:120]
    d["right"] = d["pred"] == r["expected"] or (r["expected"] == "none" and d["pred"] == "unclear")
    f.write(json.dumps(d) + "\n"); f.flush()
    if (i + 1) % 1000 == 0: print(i + 1, "/", len(rows), flush=True)
f.close(); print("done", len(rows), flush=True)
