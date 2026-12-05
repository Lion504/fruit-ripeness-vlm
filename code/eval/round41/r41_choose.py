"""Round 41: validation table, epoch choice and adoption decision (same layout as the round 40 chooser).
usage: r41_choose.py SCORE_DIR PICKS_JSON CSV
Rule (fixed before any score was seen):
 score = mean of six accuracies [p1_val_r29, parsa_val300, banana_val_new, val_lookalike overall,
 val_packeat_r41 overall, val_cut_r41 overall]; best epoch wins; any epoch within 0.003 of the best counts as a tie and
 the earliest such epoch is chosen.
 Adopt only if ALL hold vs r40-pass1-ep5 (same server, same scoring):
  (1) higher score; (2) p1_val_r29 not more than 0.5 points lower; (3) val_packeat_r41 real-fruit accuracy not lower;
  (4) val_cut_r41 not lower; (5) banana_val_new not more than 0.5 points lower;
  (6) val_packeat_r41 look-alike rejection not lower.
Right answer: pred == expected, or expected none and pred unclear."""
import csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

sd, picks, out_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
assert not picks.exists(), picks
EPOCHS = [1, 2, 3, 4, 5]
MODELS = [f"r41-pass1-ep{e}" for e in EPOCHS] + ["r40-pass1-ep5", "r33-pass1-ep4"]
REF = "r40-pass1-ep5"
SIX = ["p1_val_r29", "parsa_val300", "banana_val_new", "val_lookalike", "val_packeat_r41", "val_cut_r41"]
SPLIT = ("val_lookalike", "val_packeat_r41")


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


table, csv_rows = {}, []
nrows = len(json.load(open(sd / "rows.json")))
for m in MODELS:
    res = [json.loads(l) for l in open(sd / f"results_{m}.jsonl")]
    assert len(res) == nrows, (m, len(res), nrows)
    errs = sum(r["pred"] is None for r in res)
    by = defaultdict(list)
    for r in res:
        by[r["set"]].append(r)
        if r["set"] in SPLIT:
            by[r["set"] + (":lookalike" if r["expected"] == "none" else ":real_fruit")].append(r)
        if r["set"] in ("val_packeat_r41", "val_cut_r41"):
            by[r["set"] + "/cls:" + r["cls"]].append(r)
    t = {"request_errors": errs}
    for g in sorted(by):
        rs = by[g]; k = sum(r["right"] for r in rs)
        conf = defaultdict(Counter)
        for r in rs:
            conf[r["expected"]][str(r["pred"])] += 1
        t[g] = dict(n=len(rs), correct=k, accuracy=round(k / len(rs), 4), confusion={e: dict(c) for e, c in conf.items()})
        lo, hi = wilson(k, len(rs))
        csv_rows.append(dict(round="r41_val", model=m, fruit="pass1", split=g, source="validation", n=len(rs), correct=k,
                             accuracy=round(k / len(rs), 4), acc_ci_low=lo, acc_ci_high=hi, invalid=sum(r["pred"] is None for r in rs),
                             confusion=json.dumps(t[g]["confusion"]),
                             note="fruit naming; none or unclear count as right for expected none"))
    t["score6"] = round(sum(t[g]["correct"] / t[g]["n"] for g in SIX) / 6, 5)
    csv_rows.append(dict(round="r41_val", model=m, fruit="pass1", split="score6", source="validation",
                         accuracy=t["score6"], note="mean of " + " ".join(SIX)))
    table[m] = t

best = max(table[f"r41-pass1-ep{e}"]["score6"] for e in EPOCHS)
pick = min(e for e in EPOCHS if table[f"r41-pass1-ep{e}"]["score6"] >= best - 0.003)
P, B = table[f"r41-pass1-ep{pick}"], table[REF]
acc = lambda t, g: t[g]["correct"] / t[g]["n"]
notlower = lambda g: dict(r41=acc(P, g), r40=acc(B, g), ok=P[g]["correct"] >= B[g]["correct"])
drop05 = lambda g: dict(r41=acc(P, g), r40=acc(B, g), ok=acc(P, g) >= acc(B, g) - 0.005 - 1e-12)
cond = {
    "1_higher_score": dict(r41=P["score6"], r40=B["score6"], ok=P["score6"] > B["score6"]),
    "2_p1_val_r29_drop_le_0.5pt": drop05("p1_val_r29"),
    "3_val_packeat_r41_real_fruit_not_lower": notlower("val_packeat_r41:real_fruit"),
    "4_val_cut_r41_not_lower": notlower("val_cut_r41"),
    "5_banana_val_new_drop_le_0.5pt": drop05("banana_val_new"),
    "6_val_packeat_r41_lookalike_rejection_not_lower": notlower("val_packeat_r41:lookalike"),
}
adopt = all(c["ok"] for c in cond.values())
json.dump(dict(rule=__doc__, models=MODELS, reference=REF, table=table, best_score=best, chosen_epoch=pick,
               chosen_model=f"r41-pass1-ep{pick}", adoption_conditions=cond, adopted=adopt), open(picks, "x"), indent=1)

cols = ["round", "model", "fruit", "split", "source", "n", "correct", "accuracy", "acc_ci_low", "acc_ci_high",
        "balanced_accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high", "weighted_f1", "mae", "mse", "qw_kappa",
        "unclear", "invalid", "per_stage", "confusion", "note"]
new = not out_csv.exists()
with open(out_csv, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    w.writerows(csv_rows)

G = SIX[:4] + ["val_lookalike:lookalike", "val_lookalike:real_fruit", "val_packeat_r41", "val_packeat_r41:real_fruit",
               "val_packeat_r41:lookalike", "val_cut_r41"]
print("model | " + " | ".join(G) + " | score6 | errors")
for m in MODELS:
    t = table[m]
    print(m, "|", " | ".join(f"{t[g]['correct']}/{t[g]['n']} {t[g]['accuracy']:.4f}" for g in G), "|", t["score6"], "|", t["request_errors"])
for s in ("val_packeat_r41", "val_cut_r41"):
    print(f"\nper class {s}: class | n | " + " | ".join(MODELS))
    for g in sorted(k for k in table[MODELS[0]] if k.startswith(s + "/cls:")):
        print(g.split(":", 1)[1], "|", table[MODELS[0]][g]["n"], "|", " | ".join(str(table[m][g]["correct"]) for m in MODELS))
print("\nconfusion (expected -> answers) of the chosen epoch on val_packeat_r41 per class:")
for g in sorted(k for k in P if k.startswith("val_packeat_r41/cls:")):
    print(" ", g.split(":", 1)[1], P[g]["confusion"])
print("\nbest", best, "chosen epoch", pick)
for k, c in cond.items():
    print(k, c)
print("ADOPTED" if adopt else "NOT ADOPTED")
