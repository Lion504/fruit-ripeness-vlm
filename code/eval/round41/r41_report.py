"""Round 41 test report.
usage: r41_report.py TEST_DIR E2E_R41_DIR E2E_R40_DIR E2E_PUBLISHED_DIR CHOSEN_NAME
Right answer for fruit naming: pred == expected, or expected none and pred unclear.
McNemar: exact two-sided binomial test on the discordant pairs (chosen vs r40-pass1-ep5 and chosen vs r33-pass1-ep4)."""
import json, sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

td, e2e, e40, pub, chosen = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
MODELS = [chosen, "r40-pass1-ep5", "r33-pass1-ep4"]
res = {m: [json.loads(l) for l in open(td / f"results_{m}.jsonl")] for m in MODELS}
rows = json.load(open(td / "rows.json"))
for m in MODELS:
    assert len(res[m]) == len(rows) and all((a["set"], a["path"]) == (b["set"], b["path"]) for a, b in zip(res[m], rows)), m
print("request errors:", {m: sum(d["pred"] is None for d in res[m]) for m in MODELS})


def mcnemar(a, b, other):
    """a, b: lists of booleans (right) on the same items"""
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b)); n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(n01, n10) + 1)) / 2 ** n)
    return f"chosen {sum(a)} vs {other} {sum(b)}; chosen right/{other} wrong {n01}, {other} right/chosen wrong {n10}, exact p={p:.4g}"


def table(setname, title):
    print(f"\n== {title}")
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if r["set"] == setname:
            by[(r["expected"], r["cls"])].append(i)
    print("expected|class|n|" + "|".join(MODELS) + f"|answers {chosen}|answers r40-pass1-ep5")
    tot = defaultdict(Counter)
    for (e, c), ks in sorted(by.items()):
        cells = [str(sum(res[m][x]["right"] for x in ks)) for m in MODELS]
        for grp in (["look-alike (expected none)"] if e == "none" else [f"real {e}", "real fruit all"]):
            tot[grp]["_n"] += len(ks)
            for m in MODELS:
                tot[grp][m] += sum(res[m][x]["right"] for x in ks)
        print(f"{e}|{c}|{len(ks)}|" + "|".join(cells) + "|" + str(dict(Counter(res[chosen][x]["pred"] for x in ks)))
              + "|" + str(dict(Counter(res["r40-pass1-ep5"][x]["pred"] for x in ks))))
    print("totals: group | n | " + " | ".join(MODELS))
    for g, c in tot.items():
        print(g, "|", c["_n"], "|", " | ".join(f"{c[m]} ({c[m] / c['_n']:.4f})" for m in MODELS))


table("test_packeat", "Packeat real-world test (2,316)")
table("studio", "Fruits-360 studio test (30 per class, 31 classes)")

print("\n== fruit naming (pass 1 only, same server) per test set")
sets = sorted({r["set"] for r in rows if r["set"] not in ("test_packeat", "studio")})
print("set|n|" + "|".join(MODELS) + f"|answers {chosen}|answers r40-pass1-ep5")
for s in sets:
    ks = [i for i, r in enumerate(rows) if r["set"] == s]
    print(f"{s}|{len(ks)}|" + "|".join(str(sum(res[m][k]["right"] for k in ks)) for m in MODELS) + "|"
          + str(dict(Counter((res[chosen][k]["expected"], res[chosen][k]["pred"]).__repr__() for k in ks))) + "|"
          + str(dict(Counter((res["r40-pass1-ep5"][k]["expected"], res["r40-pass1-ep5"][k]["pred"]).__repr__() for k in ks))))
FR = [i for i, r in enumerate(rows) if r["set"] not in ("test_packeat", "studio", "negatives", "neg_r39_test", "extra_photo")]
print("fruit photos all", len(FR), "|", " | ".join(f"{m} {sum(res[m][k]['right'] for k in FR)}" for m in MODELS))
print("neg_r39_test per category (chosen / r40 / r33), only categories where any model missed:")
cat = defaultdict(list)
for i, r in enumerate(rows):
    if r["set"] == "neg_r39_test":
        cat[r["cls"]].append(i)
for c, ks in sorted(cat.items()):
    v = [sum(res[m][k]["right"] for k in ks) for m in MODELS]
    if min(v) < len(ks):
        print(" ", c, len(ks), *v)

print("\n== two-pass test: e2e_r41 vs e2e_r40 vs published e2e_noname")
ld = lambda d: {(x["set"], x["path"]): x for x in map(json.loads, open(d / "results.jsonl"))}
A, B, P = ld(e2e), ld(e40), ld(pub)
print("same photo keys:", A.keys() == B.keys() == P.keys(), len(A), len(B), len(P))
print("set|n|pass1 right r41 r40 pub|stage (true fruit) right r41 r40 pub|end-to-end right r41 r40 pub")
bys = defaultdict(list)
for k in A:
    bys[k[0]].append(k)
ok1 = lambda d: d.get("pass1") == d["fruit"] or (d["fruit"] == "none" and d.get("pass1") == "unclear")
DS = (A, B, P)
for s, ks in sorted(bys.items()):
    if s == "negatives":
        print(s, len(ks), "| pass1 right (none/unclear for none; unclear for unclear)", *[sum(ok1(D[k]) for k in ks if k in D) for D in DS])
        continue
    p = [sum(D[k].get("pass1") == D[k]["fruit"] for k in ks) for D in DS]
    st = [sum(D[k].get("stage_true") == D[k]["label"] for k in ks) for D in DS]
    ee = [sum(D[k].get("pass1") == D[k]["fruit"] and D[k].get("stage_routed") == D[k]["label"] for k in ks) for D in DS]
    print(f"{s}|{len(ks)}|{p[0]} {p[1]} {p[2]}|{st[0]} {st[1]} {st[2]}|{ee[0]} {ee[1]} {ee[2]}")
FK = [k for k in A if k[0] != "negatives"]
print("fruit photos", len(FK), "| pass1 right", *[sum(D[k]["pass1"] == D[k]["fruit"] for k in FK) for D in DS],
      "| end-to-end right", *[sum(D[k]["pass1"] == D[k]["fruit"] and D[k].get("stage_routed") == D[k]["label"] for k in FK) for D in DS])
for nm, D in zip(("r41", "r40", "published"), DS):
    print(f"pass1 wrong answers on fruit photos {nm}:", dict(Counter((D[k]["fruit"], D[k]["pass1"]).__repr__() for k in FK if D[k]["pass1"] != D[k]["fruit"])))

print("\n== McNemar (exact)")
PL = [i for i, r in enumerate(rows) if r["set"] == "test_packeat" and r["expected"] == "none"]
PR = [i for i, r in enumerate(rows) if r["set"] == "test_packeat" and r["expected"] != "none"]
FC = [i for i, r in enumerate(rows) if r["set"] == "frame_cut"]
rt = lambda m, ks: [res[m][k]["right"] for k in ks]
for other, short in (("r40-pass1-ep5", "r40"), ("r33-pass1-ep4", "r33")):
    print(f"-- chosen vs {other}")
    print("Packeat look-alike rejection", len(PL), mcnemar(rt(chosen, PL), rt(other, PL), short))
    print("Packeat real fruit", len(PR), mcnemar(rt(chosen, PR), rt(other, PR), short))
    print("frame_cut (pass 1, same server)", len(FC), mcnemar(rt(chosen, FC), rt(other, FC), short))
    print("fruit naming 2,210, same server pass-1 only", len(FR), mcnemar(rt(chosen, FR), rt(other, FR), short))
print("two-pass fruit naming 2,210, e2e_r41 vs e2e_r40", len(FK),
      mcnemar([A[k]["pass1"] == A[k]["fruit"] for k in FK], [B[k]["pass1"] == B[k]["fruit"] for k in FK], "r40"))
print("two-pass fruit naming 2,210, e2e_r41 vs published e2e_noname (r33 pass 1)", len(FK),
      mcnemar([A[k]["pass1"] == A[k]["fruit"] for k in FK], [P[k]["pass1"] == P[k]["fruit"] for k in FK], "pub"))
FCK = [k for k in FK if k[0] == "frame_cut"]
print("two-pass frame_cut naming, e2e_r41 vs e2e_r40", len(FCK),
      mcnemar([A[k]["pass1"] == A[k]["fruit"] for k in FCK], [B[k]["pass1"] == B[k]["fruit"] for k in FCK], "r40"))
print("two-pass frame_cut naming, e2e_r41 vs published", len(FCK),
      mcnemar([A[k]["pass1"] == A[k]["fruit"] for k in FCK], [P[k]["pass1"] == P[k]["fruit"] for k in FCK], "pub"))
