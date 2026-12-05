# Grading fruit ripeness with a 0.8-billion-parameter vision-language model

## Summary

Four LoRA add-ons, 12-24 MB each, turn Qwen3.5-0.8B into a ripeness grader
for banana (4 stages), apple (3 stages) and tomato (2 stages). The first add-on
names the fruit; the second grades it. On held-out test photos from six public
datasets the two-pass system reaches 81.4% on banana, 93.4% on apple, 93.8% on
field tomatoes and 88.2% on conveyor-belt tomato crops, and names the fruit
correctly on 99.2% of 2,210 photos. It answers "none" for 298 of 300 photos
of everyday objects and other produce. Without the add-ons, the same model scores
31.8%, 45.4%, 81.1% and 57.0%.

The benchmark photos share the style of the training photos, and they hid a real problem. On 2,316
real photos of packed produce from shops and homes (Packeat test split), the first fruit-naming add-on (v1.0.0)
named almost every look-alike (orange, lemon, nectarine, pepper and others) as one of the three fruits (3 of 2,013
rejected), and the retrained one (v1.0.1) answered "none" for nearly everything, real fruit included (40 of 303 real
fruits named right). The current release (v1.1.0) names 295 of 303 real fruits right and rejects 1,909 of 2,013
look-alikes. That test guided the design of v1.1.0, and some benchmark results moved down slightly; section 5 and the
limitations say how far the numbers can be trusted.

I ran all 9 public fruit ripeness models I could find with downloadable
weights on the same photos. The add-ons are significantly more accurate than
each of them (exact paired McNemar tests, not corrected for multiple comparisons), with one exception: on ParsaVictor's
own tomato test set the two models are level (88.2% against 88.6%, p = 0.80).

## 1. Why a small vision-language model

A ripeness grader that runs next to an app should be small, run offline, give
answers a program can read, and say when a photo is not a supported fruit or
too poor to judge. Most public ripeness models are single-fruit image
classifiers that always output one of their classes. A small vision-language
model can do all of this with one base model: switch a small add-on per task
and force the answer into a fixed JSON schema.

Qwen3.5-0.8B was the base. In 4-bit form (Q4_K_M) with its vision projector and
the four add-ons, the whole system is about 810 MB and answers a photo in about
0.27 s (median, two passes) on one consumer GPU.

## 2. Data

| Fruit | Dataset | Licence | Used as |
| --- | --- | --- | --- |
| Banana | BananaImageBD v2 | CC BY 4.0 | train / val / test |
| Banana | BananaID (Mendeley h6n5srjjyw); Ambon variety left out, its peel stays green | CC BY 4.0 | train / val / test |
| Banana | Banana Prata Catarina (Mendeley 7vb4djkbrc); 8 peel-colour degrees mapped 1-2 unripe, 3-5 turning, 6-7 ripe, 8 overripe | CC BY 4.0 | train / val / test |
| Apple | Multi-Stage Apple Dataset (Mendeley gfcmdbvw65 v4), crops from the masks | CC BY 4.0 on the record, CC BY-NC 4.0 in the article | train / val / test |
| Tomato | OpenField-BD Tomato Maturity (Zenodo 20176021); green and half-ripe = not_yet, fully ripe = ready | CC BY 4.0 | train / val / test |
| Tomato | ParsaVictor tomato ripeness crops (160 px conveyor crops); raw and half_ripe = not_yet, ripe = ready, rotten left out | CC BY 4.0 | their train split for training, their valid split for validation, their test split for testing |
| None (fruit naming only) | COCO 2017, validation images (cocodataset.org); objects such as laptops, cups, chairs, people, animals, cars, balls, plus oranges, broccoli and carrots, cropped to the object box with a 10% margin, and whole scenes. Photos with an apple, banana or food box were left out, and photos with a NoDerivs licence | licence of each photo: CC BY 2.0, CC BY-SA 2.0, CC BY-NC 2.0 or CC BY-NC-SA 2.0 (the COCO annotations themselves are CC BY 4.0, COCO terms of use) | 380 train / 75 validation / 73 test |
| None (fruit naming only) | Open Images V7, validation and test image sets; other produce (grape, grapefruit, cucumber, pumpkin, pineapple, strawberry, pear, peach, lemon and others), objects, people, animals. Photos labelled apple, banana, tomato, salad, pizza, sandwich, hot dog or cake were left out | only photos whose own licence is CC BY 2.0; annotations CC BY 4.0 | 1,031 / 207 / 209 |
| None (fruit naming only) | Fruits-360, 100x100 images; other fruit and vegetable varieties on a white background (folders named apple, banana or tomato left out) | CC BY-SA 4.0 | 89 / 18 / 18 |
| None and the three fruits (fruit naming, v1.1.0) | Packeat (Zenodo 16901178), real photos of packed produce in shops and homes: training split for training and validation (real apples, tomatoes, bananas, and look-alikes as "none"), test split for the real-world test; spoiled and for-cropping photos left out | CC BY 4.0 | 5,316 train photos; validation photos from held-out samples; 2,316 test photos |
| None (v1.1.0) | Open Images V7 train images of look-alike classes (orange, lemon, lime, grapefruit, pepper, peach, pear, pomegranate, mango, strawberry, cucumber, zucchini, mandarin, apricot, plum, persimmon, cherry, guava, quince, papaya, kumquat and others); photos labelled apple, banana or tomato (also cherry or plum tomato), by a person or by the machine labeller, left out | only photos whose own licence is CC BY 2.0; annotations CC BY 4.0 | 1,875 train |
| None (v1.1.0) | iNaturalist research-grade photos of persimmon, cherry, plantain, quince, apricot and plum (public API, 4 December 2026, one photo per observation, at most 8 per observer) | each photo's own licence: 867 CC BY-NC, 107 CC BY, 28 CC0, 15 CC BY-SA | 1,017 train |
| None (v1.1.0) | FruitNet (Mendeley Data b6fftwbr2v v3), good-quality lime, orange, guava and pomegranate (augmented copies skipped) | CC BY 4.0 | 717 train |
| None and studio fruit (v1.1.0) | Fruits-360 100x100 Training folders of the same classes: 23 look-alike folders as "none" (1,000), 8 apple, tomato and banana folders as studio controls (358) | CC BY-SA 4.0 | 1,358 train |

Split rules:
- Photos of one banana (several views, or burst photos taken seconds apart)
  stay in one split.
- The non-fruit photos of round 39: no source photo is in two splits (checked
  for COCO and Open Images photos; Fruits-360 is split by variant folder).
  Not checked: the same Flickr photo appearing in both COCO and Open Images
  under different splits.
- Packeat: photos of one sample (layout) stay in one split, and the training samples were split 85/15 into training and
  validation by sample. No Packeat test sample is in the training data.
- v1.1.0: every training and validation photo added since v1.0.1 was compared with every test photo (benchmark, non-fruit
  and Packeat) using the 64-bit difference hash; anything within 4 bits was removed (within a split, 2 bits).
  Afterwards the check was repeated for all 18,015 unique training images against the Packeat test and the benchmark sets:
  0 hits against the Packeat test; against the benchmark sets no hit apart from one Packeat tomato that collides with 5 photos
  (1 cut-off banana, 4 photos without fruit) by hash only, which I take to be hash collisions, not copies.
- Added ParsaVictor training crops were compared with every test and validation
  crop using a 64-bit difference hash; anything within 6 bits was removed. A
  visual check showed the removed pairs were look-alikes rather than copies, so
  the filter errs on the safe side.

Robustness sets, made from BananaImageBD test photos: banana small in the
frame (80), partly cut off (80), on new backgrounds (160). A matching
small-in-frame validation set was made from validation photos only, so that
no choice was made on a test set.

## 3. Method

- **Add-ons:** LoRA on the language layers (attention of the 6 full-attention
  layers, feed-forward blocks of all 24 layers); vision encoder frozen. Rank 16,
  rank 32 for banana. The linear-attention layers were not adapted because the
  GGUF converter cannot export them.
- **Loss** on the answer value only, with inverse-frequency class weights
  (capped at 3).
- **Augmentation:** flips, crops (and, for fruit naming, crops that keep only
  part of the fruit), rotations filled from background photos, fruit pasted
  small onto backgrounds, low-resolution round trips (shrink to 48-160 px and
  back), colour jitter without hue shift, blur. For v1.1.0 fruit naming also
  `EDGE_CUT`: in 20% of the banana, apple and tomato photos the photo is moved 25-45%
  past one frame edge and the rest of the frame is filled with a background patch, so a partly cut-off fruit is still named
  (never applied to "none" photos). Dark or heavily blurred photos
  are trained as "unclear". Fruit naming answers "none" for background
  patches, plain or noise images, (since round 39) 1,500 photos of
  everyday objects and other produce and (since v1.1.0) look-alike fruit and vegetables.
- **Answers** are forced into a JSON schema (`{"stage": ...}` with an enum),
  temperature 0, thinking off.
- **Prompts:** the add-ons were trained with a first prompt sentence a few
  words longer than the published one. The final results below use the
  published prompts; compared with the training wording, 11 of 2,301 test
  answers changed, none of the differences significant.

## 4. Evaluation protocol

- Every epoch of every training round was scored on validation; the epoch was
  chosen by a rule fixed beforehand (validation macro F1, or a mean of two
  validation sets). The choice was written to a file before any test ran
  (`results/picks_*.json`; timing in `results/picks_provenance.csv`), and
  each test was run once per round. Exception: the Packeat real-shop test
  (section 5, rounds 40 and 41) was run for v1.0.0, v1.0.1, round 40 and
  v1.1.0, and round 40's errors on it guided round 41's training data.
- Metrics for every run: accuracy with 95% Wilson range, balanced accuracy,
  per-stage precision / recall / F1, macro F1 with 95% bootstrap range,
  weighted F1, MAE and MSE in stages, quadratic weighted kappa, confusion
  matrix, counts of "unclear" and invalid answers.
- Comparisons on the same photos use the exact two-sided McNemar test.
- Public models were run with their own preprocessing; labels were mapped to
  mine, and where a model has fewer stages my labels and answers were merged
  the same way.

### A scoring fault I found and fixed

Scoring the same add-on file twice gave different answers (up to 16 of 447).
The cause: llama-server keeps the computed start of the prompt (the system
prompt, the same for every photo) and reuses it for the next request, even when
the next request uses a different add-on. An add-on scored after another one on
the same server was therefore partly run with the other add-on. With
`"cache_prompt": false` the answers are identical across servers, restarts and
add-on orders (`results/scoring_fault_check.csv`). Every round was scored again with the fix, epochs were chosen
again, and all numbers in this report are from the fixed scoring.

## 5. Results

### Round by round (clean scoring, test sets, stage add-on with the true fruit, training prompts)

| Round | Change | Banana 447 | Banana small in frame | Tomato 418 | Tomato ParsaVictor 721 |
| --- | --- | --- | --- | --- | --- |
| 29 | first add-ons (BananaImageBD only for banana) | 69.4% | 66.3% | 94.0% | 75.0% (119 "unclear") |
| 30 | banana: + BananaID + Prata Catarina | 77.9% | 82.5% | | |
| 31 | low-resolution augmentation | 77.6% | 78.8% | 93.8% | 83.5% (39 "unclear") |
| 32 | tomato: + 2,500 ParsaVictor train crops | | | 94.3% | 87.4% |
| 33 | fruit naming: low-resolution and partial-fruit augmentation, ParsaVictor crops | | | | |
| 34 | banana: rank 32 | 82.1% | 58.8% | | |
| 35 | banana: rank 32 + low-resolution augmentation | 81.7% | 87.5% | | |
| 36 | tomato: + 6,000 ParsaVictor train crops | | | 93.5% | 88.9% |
| 39 | fruit naming: + 1,500 non-fruit photos as "none" (stage add-ons unchanged) | | | | |
| 40 | fruit naming: + look-alike and real everyday photos (not released) | | | | |
| 41 | fruit naming: + hard examples, `EDGE_CUT` (v1.1.0; stage add-ons unchanged) | | | | |

Fruit naming on the ParsaVictor validation crops rose from 80.0% (round 29) to
97.7% (round 33); the round 29 add-on often called these small crops "none" or
"apple".

Round 34 shows why a small-in-frame validation set mattered: the larger banana
add-on was best on normal photos but failed on small bananas. Round 35, chosen
on both validation sets, kept most of the gain and fixed small bananas. On the
447 banana test photos round 35 beats round 30 on 30 photos and loses on 13
(p = 0.014); on Prata Catarina, 14 vs 3 (p = 0.013).

### Final system (two-pass)

| Test set | Photos | Accuracy | Macro F1 | MAE | Kappa |
| --- | --- | --- | --- | --- | --- |
| Banana | 447 | 81.4% [77.6-84.8] | 0.809 [0.773-0.843] | 0.20 | 0.90 |
| BananaImageBD part | 80 | 95.0% | 0.950 | 0.05 | 0.98 |
| BananaID part | 220 | 82.7% | 0.821 | 0.19 | 0.90 |
| Prata Catarina part | 147 | 72.1% | 0.695 | 0.29 | 0.81 |
| Banana small in frame | 80 | 86.3% | 0.875 | 0.13 | 0.94 |
| Banana cut off | 80 | 81.3% | 0.844 | 0.12 | 0.95 |
| Banana new backgrounds | 160 | 90.0% | 0.901 | 0.11 | 0.95 |
| Apple | 304 | 93.4% [90.1-95.7] | 0.926 | 0.05 | 0.97 |
| Tomato, field | 418 | 93.8% [91.0-95.7] | 0.890 | 0.06 | 0.78 |
| Tomato, ParsaVictor test | 721 | 88.2% [85.7-90.4] | 0.863 | 0.11 | 0.73 |

These are the numbers of v1.1.0 (fruit naming round 41 epoch 4, `results/final_two_pass.csv`); the stage add-ons are the
same as in v1.0.0, so the stage step is unchanged (given the right fruit the stage is right on 1,971 of 2,210 photos) and the
two-pass numbers differ between versions only where the naming answer differs. v1.0.1 had apple 94.4%, ParsaVictor 88.5%,
banana small in frame 87.5% and cut off 82.5% (`results/final_two_pass_v1.0.1.csv`); the two-pass total over the 2,210 fruit
photos is 1,954 right (88.4%) against 1,961.

Fruit naming: 2,192 of 2,210 fruit photos right (99.2%); 89 of the 91 photos without
a supported fruit answered "none" or "unclear" (two are called "apple"); 298 of 300 non-fruit photos
answered "none" (sections below); on the Packeat test 295 of 303 real fruits are named right and 1,909 of 2,013 look-alikes
are answered "none". Per-stage F1, banana: unripe
0.87, turning 0.67, ripe 0.84, overripe 0.86; apple: immature 0.98,
semi-mature 0.86, mature 0.93.

### Round 39: fruit naming with non-fruit photos

The fruit-naming add-on of round 33 named a photo of a desktop computer "apple".
Its "none" training examples were background patches cut from fruit photos and
plain or noise images, and my "none" tests (91 photos: 60 background patches, 11
landscapes, 20 dark photos) had the same gap, so the problem was not visible. I
built a new set of non-fruit photos (section 2), 1,500 for training, 300 for
validation and 300 for testing, retrained with the round 33 recipe plus these
photos as "none" (`NEG_EXTRA`), and chose the epoch on validation before any
test: among the epochs whose fruit naming on the three existing validation
groups (1,516 photos) was within 0.5 points of round 33, the one with most of
the 300 non-fruit validation photos right (epoch 6, 298 of 300; round 33: 139).
Epoch 2 had all 300 right but was not eligible: its fruit naming was 1,478 of
1,516, 1.8 points below round 33 (1,505).
The test was run once.

| Fruit-naming test | Round 33 (first release) | Round 39 |
| --- | --- | --- |
| All 2,210 fruit photos | 2,199 (99.5%) | 2,199 (99.5%) |
| Banana 447 / small in frame 80 / cut off 80 / new backgrounds 160 | 447 / 78 / 76 / 160 | 447 / 79 / 75 / 160 |
| Apple 304 | 304 | 303 |
| Tomato 418 / ParsaVictor 721 | 416 / 718 | 418 / 717 |
| 91 photos without a supported fruit | 91 | 91 |
| New non-fruit photos 300 | 152 (50.7%) | 299 (99.7%) |

By kind of photo (right out of photos, round 33 then round 39): other produce
7/78 then 77/78, Fruits-360 produce 0/18 then 18/18, balls and round objects
6/23 then 23/23, electronics 38/48 then 48/48, household 24/39 then 39/39,
people 20/27 then 27/27, shoes and toys 19/27 then 27/27, animals and cars
21/23 then 23/23, scenes 17/17 then 17/17. The round 33 add-on called 87 of its
148 misses "tomato", 47 "apple" and 14 "banana". The one round 39 miss is a
peach called "apple". The desktop-computer photo is now answered "none".

The two-pass system with the stage add-ons unchanged got 1,961 of the 2,210 fruit photos (88.7%)
right end to end with both naming add-ons (apple 288 then 287, banana cut off
67 then 66, banana small in frame 69 then 70, field tomato 390 then 392,
ParsaVictor 639 then 638, banana test and new backgrounds equal). The final tables in
this report use v1.1.0 (next subsection); this subsection is the v1.0.1 step. Per-photo answers: `test_sets/test_nonfruit_r39.csv`
and `test_sets/answers_two_pass_v1.0.1.csv` (the two-pass answers of v1.0.1); metrics: `results/rounds_r39_pass1.csv`,
`results/rounds_e2e_r39.csv`.

### Rounds 40 and 41: look-alikes and real shop and home photos (v1.1.0)

**The problem.** The benchmark and non-fruit tests all come from sources that look like the training photos. To see how
the fruit-naming add-ons behave on ordinary photos I used the test split of Packeat (real photos of packed produce taken
in shops and homes): 2,316 photos in 589 samples, of which 303 show a real apple, tomato or banana and 2,013 show one of 20
look-alikes (orange, tangerine, lemon, lime, pomelo, pear, nectarine, apricot, plum, mango, pomegranate, red, green, yellow
and elongated pepper, cucumber, zucchini, purple onion, potato, melon) that must be answered "none". Whole samples were
chosen (all views of one sample stay together), spoiled and for-cropping photos left out. The answers of the three
add-ons are in `test_sets/test_packeat.csv`.

- v1.0.0 (round 33) rejected 3 of 2,013 look-alikes and named 231 of 303 real fruits right (apples 29 of 101, mostly called
  "tomato"). It names whatever supported fruit is closest in shape or colour.
- v1.0.1 (round 39) rejected 2,012 of 2,013 look-alikes but named only 40 of 303 real fruits right (apples 0 of 101,
  tomatoes 2 of 100, bananas 38 of 102): it answers "none" for almost any photo whose style it has not seen with a real
  apple, tomato or banana. Its benchmark numbers did not show this because those photos share the style of its training
  photos. This is why v1.1.0 was made.

**Data.** Round 40 (not released) trained with a list of 9,457 photos added to the round 33 and round 39 rows: 1,200
ParsaVictor tomatoes; 4,609 look-alike photos of 30 kinds as "none" (Open Images 1,875, iNaturalist 1,017, FruitNet 717,
Fruits-360 training folders 1,000); 358 Fruits-360 studio apples, tomatoes and bananas; and from the Packeat training split
2,100 real apples, tomatoes and bananas (1,055 samples) and 1,190 look-alikes (599 samples). Large photos (Packeat
1,440-1,920 px, Open Images and iNaturalist up to 1,024 px) were shrunk to a long side of 1,024 px for training, because the
first start ran out of GPU memory (it needed about 19 GB against 9.5 GB in rounds 33 and 39); test photos were not changed. Round 41 (v1.1.0) added hard examples: I scored round 40
epoch 5 on 23,035 training-split photos (Packeat training, Open Images, iNaturalist); 2,237 were wrong (1,432 look-alikes
called "apple", 167 called "tomato", 21 called "banana", 491 real fruit called "none", 126 real fruit called another
fruit; nectarine alone was wrong on 1,059 of 1,944). The v1.1.0 list has 13,054 rows: the round 40 list, up to 200 more
Packeat training photos for each weak look-alike (nectarine, plum, lime, red pepper, apricot, pear, tangerine), 407 more
real tomatoes, 169 more real apples and a second copy of every hard example; nectarine is capped at 400 new photos (860 rows
in all) so that real apples are not pushed toward "none". With the earlier rows and the 1,500 round 39 non-fruit photos the
training set has 21,097 rows. All additions come from training-split samples; no test photo is used. The scripts and
what I did by hand are described in `code/lookalike/README.md`.

**Method.** Fruit naming round 33 recipe (`LOWRES=1`, `PARTIAL=1`) plus the new photos, 5 epochs, and for round 41 the
augmentation `EDGE_CUT=0.2` (above). Training took about 9 hours on one consumer GPU.

**Validation and the selection rule (fixed before any score).** Six validation sets (`code/eval/round41/README.md`): the old
fruit-naming validation (846), ParsaVictor validation (300), new-banana validation (370), look-alike validation (769),
Packeat validation from held-out samples (1,228: 340 real fruit, 888 look-alikes) and cut-off versions of the banana, apple and
tomato validation photos (1,140). The score is the mean of the six accuracies. A candidate is adopted only if it beats round
40 epoch 5 on the score and loses nowhere: old fruit naming and new bananas by at most 0.5 points, real fruit, cut-off
photos and look-alike rejection not lower. Round 40 epoch 5 (score 0.981 on the five validation sets it had then) met this and was tested once, but it was not released: on the Packeat test it still named nectarines "apple" (58 of
102), lime, red pepper and plum under-rejected (78, 77 and 80 of about 100), and real tomatoes 88 of 100 (10 called "none").
Round 41 was designed to fix those, using training photos only.

**The 30 against 64 token issue.** The validation scorer stopped answers at 30 tokens. The round 41 add-on writes its JSON
with extra spaces and line breaks (about 33 to 36 tokens, at most 57 seen), so from epoch 3 on 63, 90 and 124 answers were cut
off, did not parse and counted as wrong. Scored at 30 tokens, no epoch beat round 40 epoch 5 (epoch 4: 0.9730 against
0.9734) and every epoch lost real fruit: not adopted under the rule as fixed. Re-asking only the failed photos gave the
same answers at 64 and 200 tokens. I use a 64-token limit in practice, so I scored every add-on again at 64 tokens. **I made that change
after I had seen the 30-token scores.** The rule, the validation sets and the add-ons did not change. At 64 tokens:

| Validation (64 tokens) | old naming | ParsaVictor | new bananas | look-alike set | Packeat val | real fruit | look-alikes | cut-off | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r41 epoch 3 | 98.6 | 95.0 | 99.7 | 98.4 | 95.0 | 90.6 | 96.7 | 98.1 | 0.9748 |
| **r41 epoch 4** | 99.4 | 97.3 | 100 | 99.6 | 95.9 | 97.4 | 95.3 | 98.9 | **0.9852** |
| r41 epoch 5 | 99.3 | 97.3 | 100 | 99.6 | 95.5 | 97.1 | 94.9 | 99.0 | 0.9847 |
| r40 epoch 5 | 99.3 | 99.0 | 100 | 99.7 | 88.0 | 95.6 | 85.1 | 98.0 | 0.9734 |

(epochs 1 and 2 scored below 0.97 in both scorings.) Epoch 4 passes all six conditions and was chosen; ParsaVictor, which is
not one of the conditions, is lower (97.3 against 99.0). Rows for every epoch: `results/rounds_r41_64.csv`. The test was then
run once.

**Test (run once).** Fruit naming of four add-ons on the same photos, all on one server:

| Test | v1.0.0 | v1.0.1 | round 40 (not released) | **v1.1.0** |
| --- | --- | --- | --- | --- |
| Packeat real fruit named right (303) | 231 | 40 | 287 | **295** (97.4%) |
| real apples (101) / bananas (102) / tomatoes (100) | 29 / 102 / 100 | 0 / 38 / 2 | 98 / 101 / 88 | 100 / 102 / 93 |
| Packeat look-alikes answered "none" (2,013) | 3 | 2,012 | 1,818 | **1,909** (94.8%) |
| Packeat, all photos right (2,316) | 234 | 2,052 | 2,105 | **2,204** (95.2%) |
| Benchmark fruit photos named right (2,210) | 2,199 | 2,199 | 2,195 | 2,192 |
| Two-pass, fruit and stage right (2,210) | 1,961 | 1,961 | 1,957 | 1,954 |
| Non-fruit test (300), "none" | 152 | 299 | 297 | 298 |
| Photos without a supported fruit (91) | 91 | 91 | 91 | 89 |

Exact paired McNemar tests (photos only one of the two got right): v1.1.0 against v1.0.1: Packeat real fruit 255 against 0
(p = 3e-77), look-alikes 1 against 104 (p = 5e-30; v1.0.1 rejects more, by rejecting nearly everything), all photos 256
against 104 (p = 6e-16). Against v1.0.0: real fruit 71 against 7 (p = 2e-14), look-alikes 1,906 against 0 (p < 1e-300).
Against round 40: look-alikes 149 against 58 (p = 2e-10), real fruit 11 against 3 (p = 0.057), benchmark fruit naming 3 against 6
(p = 0.51), cut-off bananas 2 against 0 (p = 0.5). Per class and group, Packeat: `results/packeat_test_summary.csv`.

**What got worse.** On the benchmark fruit photos naming is 2,192 right against 2,199 for both earlier add-ons (against
v1.0.0: 4 against 11 photos, p = 0.12; against v1.0.1: 1 against 8, p = 0.039). The 18 wrong: 4 of 304 apples (3 "none", 1
"tomato"), 6 of 721 ParsaVictor tomatoes (4 "none", 1 "apple", 1 "unclear"), 6 of 80 cut-off bananas ("none", against 5
with v1.0.1 and 1 with v1.0.0), 2 of 80 small-in-frame bananas ("none"). So some two-pass results moved down by 0.3 to 1.3
points (final table). Two of the 91 photos without fruit are now called "apple". In the Packeat test the weakest
look-alikes are lemon (88 of 102 rejected, 14 called "tomato"), tangerine (90 of 100), pomelo (92 of 100), pomegranate (93)
and plum (93); nectarines are still called "apple" in 25 of 102 photos (round 40: 58). Real tomatoes are 93 of 100 (7 "none").
Against round 40, v1.1.0 lost (among others) on lemon (99 to 88), tangerine (95 to 90), pomelo (97 to 92) and ParsaVictor tomatoes (719 to
715) and gained on nectarine, lime (78 to 95), red pepper (77 to 99), plum (80 to 93), pear (89 to 101 of 103) and apricot
(89 to 100).

**Cautions.**
- **The Packeat test guided the design.** I looked at where round 40 failed on this test before building round 41. The new
  training photos come only from the Packeat training split, Open Images, iNaturalist, FruitNet and Fruits-360 (checked
  against the test by file, sample id and perceptual hash), but the choice of classes and hard examples was informed by
  the test. Round 41 against round 40 is therefore not a clean held-out comparison, and the absolute scores may be
  optimistic; the comparison against v1.0.0 and v1.0.1, which the design did not use, is less affected.
- **The 64-token rescoring** was decided after the 30-token scores were seen (above).
- **Packeat is one kind of photo:** packed produce in shops and homes, many photographers. Other places, lighting, phones
  and other look-alikes (persimmon, quince, peach and plantain were trained on but are not in the test) may differ.
- **A second test, not reported.** I also ran a studio-photo test from Fruits-360 test folders. It is not independent of the
  final training data (the training used 1,358 Fruits-360 training photos of the same 31 classes, and 23 of its 930 test photos
  have a near-identical neighbouring frame in training), so I do not report its numbers.

### Against public models

These are the numbers for v1.1.0 (`results/public_models_vs_this_model.csv`); `results/public_models_vs_v1.0.1.csv` has the same for v1.0.1. Only the apple, ParsaVictor and fruit-naming rows differ.


| Public model | Test | Theirs | This model | Only this model right / only theirs right | p |
| --- | --- | --- | --- | --- | --- |
| Dhahlan2000/banana_ripeness_level_detection | banana 447, turning merged into ripe | 66.4% | 89.0% | 112 / 11 | 3e-22 |
| TCleo/banana-maturity-mobile-vit-small | banana 447, turning merged into ripe | 68.5% | 89.0% | 111 / 19 | 5e-17 |
| Reitk/banana-ripeness-classifier | banana 447 | 53.9% | 81.4% | 146 / 23 | 4e-23 |
| aryap2/kematangan-pisang-vit-b-32 | banana 447 | 51.2% | 81.4% | 172 / 37 | 5e-22 |
| Carlosmg23/fruit-ripeness-final | banana 447, turning merged into ripe | 49.0% | 89.0% | 195 / 16 | 3e-40 |
| Carlosmg23/fruit-ripeness-final | apple 304 | 32.2% | 93.4% | 189 / 3 | 4e-52 |
| ParsaVictor/tomato-ripeness-classifier-yolo26s | tomato 418 | 89.5% | 93.8% | 36 / 18 | 0.020 |
| ParsaVictor/tomato-ripeness-classifier-yolo26s | their test 721 | 88.6% | 88.2% | 30 / 33 | 0.80 |
| deanza1000/tomato-ripeness-resnet | tomato 418 | 50.0% | 93.8% | 193 / 10 | 4e-45 |
| afeefaazam/tomato-ripeness-detector | tomato 418 | 59.8% | 93.8% | 155 / 13 | 5e-32 |
| dima806/fruit_vegetable_image_detection | fruit naming 1,169 | 64.7% | 99.7% | 411 / 2 | < 1e-100 |

Two public banana models report 90-98% on their own validation photos; on my
photos they score 51-54%. Accuracy on one dataset says little about photos
from another, which is why every model here, mine included, is tested on
several datasets.

## 6. Limitations

- Three fruits; tomato has only two stages.
- Banana "turning" (F1 0.67) and Prata Catarina photos (72.1%) are the weak
  spots. Stage boundaries differ between datasets.
- Half-ripe tomatoes called "ready" are most of the remaining tomato errors.
- Rejecting unsupported photos was tested on 91 photos (patches, landscapes,
  dark photos), on 300 photos of objects and other produce, and on 2,013 real
  shop and home photos of 20 look-alikes (Packeat). The 300 come
  from the same three sources as 1,500 of the training photos (different photos,
  same kind of data), so 298 of 300 will not hold for every real photo. In the
  Packeat test 94.8% of the look-alikes are rejected; lemons (88 of 102),
  tangerines (90 of 100), pomelos (92 of 100) and pomegranates and plums
  (93 of 100) are weak, and nectarines are still called "apple" in 25 of 102 photos.
  Look-alikes not in that test (for example persimmon, quince, peach and
  plantain) were trained on but not tested on real photos. A few round red or
  orange objects look close to the three fruits, and photos of products with an
  apple logo were not searched for separately.
- The Packeat test guided which look-alikes I added for v1.1.0, so its numbers are a
  fair comparison between versions but may be optimistic as an absolute score.
  The Fruits-360 studio photos I also checked are not independent of the
  training data of v1.1.0 and are not reported.
- Real fruit in Packeat: 295 of 303 named right (7 real tomatoes and 1 apple are answered "none").
- Fruit naming on the benchmark photos is slightly lower than before (2,192 against
  2,199 of 2,210) and partly cut-off bananas are sometimes answered "none" (6 of 80
  against 5 of 80 with v1.0.1 and 1 of 80 with v1.0.0).
- The fruit-naming request needs a 64-token answer limit with v1.1.0 (the
  answers are about 33 to 36 tokens, at most 57 seen); a limit of 30 cuts answers off.
- The 64-token rescoring that decided the choice of the v1.1.0 epoch was decided after the
  30-token validation scores were seen (section 5).
- The COCO annotations are CC BY 4.0 (COCO terms of use). Each COCO photo keeps
  its own Flickr licence (from the dataset's own list), which is the one recorded.
- The 300 non-fruit test photos are 300 crops from 292 source photos (eight
  photos give two crops each). 299 of the crops are different image files: one
  Open Images crop is listed twice, as "laptop" and as "tablet computer".
- Most test photos come from public benchmark datasets; the shop and home photos
  (Packeat) are one kind of real photo and other places, lighting and phones will differ.

## 7. Reproducing

Code, test lists (dataset-relative paths, crop boxes, SHA256 of every scored
photo), my answer for every test photo, all metrics and the pre-test choices
are in this repository. See README.md. The look-alike lists and the round 41 scoring are in `code/lookalike/` and
`code/eval/round41/`; both READMEs say which steps I did by hand.

## Licences

Add-ons CC BY-NC 4.0 (the apple data is marked non-commercial in its article;
the non-fruit and look-alike photos used for fruit naming are CC BY, CC BY-SA, CC BY-NC,
CC BY-NC-SA and CC0 photos, licence per photo in `test_sets/test_nonfruit_r39.csv`,
in the manifest written by `code/data_prep/build_neg_r39.py` when the set is
rebuilt (the manifest itself is not in this repository), and, for the iNaturalist and
Open Images photos used for v1.1.0, in `attribution/`);
code Apache 2.0; base model Qwen3.5-0.8B Apache 2.0; datasets as listed in
section 2.

New in v1.1.0: Packeat (CC BY 4.0), FruitNet (CC BY 4.0), iNaturalist photos under each photo's own licence
(867 CC BY-NC, 107 CC BY, 28 CC0, 15 CC BY-SA), 1,875 more Open Images photos (CC BY 2.0 per photo) and 1,358 Fruits-360
training photos (CC BY-SA 4.0).

**ShareAlike photos.** The 1,500 non-fruit training photos of v1.0.1 contain 306 ShareAlike photos (140 CC BY-SA, of which 51
from COCO and 89 from Fruits-360, plus 166 CC BY-NC-SA). v1.1.0 adds 1,373 more: 1,358 Fruits-360 photos (CC BY-SA 4.0)
and 15 iNaturalist photos (CC BY-SA). The fruit-naming add-on was therefore trained with 306 + 1,373 = 1,679 ShareAlike
photos. No photo is included in this repository or in the add-on file. Whether a trained add-on counts as an adaptation of
its training photos is not settled, and I am not a lawyer. If it does, the ShareAlike terms of those photos would not fit
CC BY-NC 4.0. The add-on stays CC BY-NC 4.0 for now; a retrain without the ShareAlike photos would remove the question and
has not been done.

## Dataset citations

- Ferdaus, M. H., Prito, R. H., Rasel, A. A. S., Ahmed, M., Saykot, M. J. H.,
  Shanta, S. S., Akter, S., Das, A. C., Islam, M. M., Hasan, M., Ali, S. (2024).
  BananaImageBD: A Comprehensive Image Dataset of Common Banana Varieties with
  Different Ripeness Stages in Bangladesh (version 2). Mendeley Data.
  https://doi.org/10.17632/ptfscwtnyz.2. CC BY 4.0. Article: Data in Brief,
  https://doi.org/10.1016/j.dib.2024.111239
- Mutrofin, S., Fatichah, C., Yuniarti, A., Setiawan, E. (2025). BananaID: An
  image dataset of banana varieties and ripeness stages in Indonesia designed
  for classification (version 1). Mendeley Data.
  https://doi.org/10.17632/h6n5srjjyw.1. CC BY 4.0.
- Martins Neto, J. L. (2023). Dataset of Banana Prata Catarina Images Labeled in
  Eight Ripeness Stages (version 1). Mendeley Data.
  https://doi.org/10.17632/7vb4djkbrc.1. CC BY 4.0.
- Wang, D., Wang, B. (2026). A Multi-Stage, Pixel-Level Annotated Apple Dataset
  for Precision Agriculture Research (version 4). Mendeley Data.
  https://doi.org/10.17632/gfcmdbvw65.4. CC BY 4.0 on the record; the
  accompanying Data in Brief article (PMC13226782) states CC BY-NC 4.0.
- Rahim, U. F., Rahman, M. M. (2026). OpenField-BD-Tomato-Maturity-Detection
  Dataset. Zenodo. https://doi.org/10.5281/zenodo.20176021. CC BY 4.0.
- Karkooti, P. (2026). Unified Tomato Detection and Ripeness Dataset.
  https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection
  (code: https://github.com/ParsaVictor/tomato-ripeness-detection). CC BY 4.0.
  Merges Tomato Defects (Universitas Hasanuddin), tomato-sxsc7 (Dai Tran Van),
  tomato_count_project (canberk), tomato-v1 (papapeto),
  tomato-detection-sorting and tomato-classification.
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D.,
  Dollar, P., Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context.
  ECCV 2014. https://cocodataset.org. Photos used with their own Flickr
  licence (CC BY 2.0, CC BY-SA 2.0, CC BY-NC 2.0, CC BY-NC-SA 2.0); 2017
  validation images and annotations.
- Kuznetsova, A., Rom, H., Alldrin, N., Uijlings, J., Krasin, I., Pont-Tuset, J.,
  Kamali, S., Popov, S., Malloci, M., Kolesnikov, A., Duerig, T., Ferrari, V.
  (2020). The Open Images Dataset V4. International Journal of Computer
  Vision 128, 1956-1981. https://doi.org/10.1007/s11263-020-01316-z. Version
  V7 files from https://storage.googleapis.com/openimages/web/. Annotations
  CC BY 4.0; only photos with their own licence CC BY 2.0 were used.
- Muresan, H., Oltean, M. (2018). Fruit recognition from images using deep
  learning. Acta Universitatis Sapientiae, Informatica 10(1), 26-42.
  https://doi.org/10.2478/ausi-2018-0002. Fruits-360 (100x100 version),
  https://github.com/fruits-360/fruits-360-100x100. CC BY-SA 4.0.
- Nesteruk, S., Illarionova, S., Elina, T., Bezzateev, S., Burnaev, E. (2025).
  Packeat: Packed Fruits and Vegetables Visual Classification and
  Segmentation Benchmark. Zenodo. https://doi.org/10.5281/zenodo.16901178.
  CC BY 4.0. Training split used for training and validation, test split for
  the real-world test.
- Meshram, V. (2022). FruitNet: Indian Fruits Dataset with quality (Good, Bad &
  Mixed quality) (version 3). Mendeley Data.
  https://doi.org/10.17632/b6fftwbr2v.3. CC BY 4.0. Lime, orange, guava and
  pomegranate (good quality) only.
- iNaturalist (https://www.inaturalist.org), research-grade observations of
  persimmon, cherry, plantain, quince, apricot and plum, queried through the
  public API on 4 December 2026; photos used under each photo's own licence,
  credited per photo in `attribution/`.
- Base model: Qwen team, Qwen3.5-0.8B. https://huggingface.co/Qwen/Qwen3.5-0.8B.
  Apache 2.0.
