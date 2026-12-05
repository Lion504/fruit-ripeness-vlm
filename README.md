# Fruit ripeness grading with a 0.8B vision-language model

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24417896.svg)](https://doi.org/10.5281/zenodo.24417896)

Training code, test lists, per-photo answers and every metric for the
[fruit ripeness add-ons for Qwen3.5-0.8B](https://huggingface.co/timo6677/qwen3.5-0.8b-fruit-ripeness-lora): four small LoRA add-ons
that name the fruit (banana, apple, tomato, none, unclear) and then grade its
ripeness stage, served with llama.cpp.

| Test set | Photos | Two-pass accuracy | Best public model I tested |
| --- | --- | --- | --- |
| Banana, 4 stages | 447 | 81.4% | 68.5% (3 stages only) |
| Apple, 3 stages | 304 | 93.4% | 32.2% |
| Tomato, field photos | 418 | 93.8% | 89.5% |
| Tomato, ParsaVictor conveyor test | 721 | 88.2% | 88.6% (their own test set) |
| Fruit naming | 2,210 | 99.2% | 64.7% (on 1,169) |
| Fruit naming, photos without a supported fruit (non-fruit test, round 39) | 300 | 99.3% (298) | not tested |
| Fruit naming on real shop and home photos (Packeat test): real fruit named / look-alikes rejected | 303 / 2,013 | 97.4% / 94.8% | not tested |

The full write-up is in [REPORT.md](REPORT.md).

## Update, 5 December 2026 (v1.1.0): fruit naming on real shop and home photos

Only the fruit-naming add-on changed (`addons/fruit_naming.gguf` on Hugging Face, SHA-256
`2d972c20c5ff45eaea047877c9c7cb259570f079e8a9170f8457fa651c6c0501`); the banana, apple and tomato stage
add-ons are the same files as before. I tested the earlier fruit-naming add-ons on the 2,316 photos of the Packeat test
split (real photos of packed produce in shops and homes): 303 real apples, tomatoes and bananas and 2,013 photos of 20
look-alikes (orange, lemon, lime, nectarine, plum, peppers, pear and others), whose right answer is "none".

- **v1.0.0** named almost every look-alike as one of the three fruits (an orange became "tomato"): only 3 of 2,013 were
  rejected, and 72 of the 303 real fruits were named wrong (mostly apples called "tomato").
- **v1.0.1** went the other way and answered "none" for almost every photo, real fruit included: only 40 of 303 real
  fruits were named right (apples 0 of 101, tomatoes 2 of 100, bananas 38 of 102). **If you use v1.0.1, please update.**
  Its benchmark results were measured correctly (`results/final_two_pass_v1.0.1.csv`), but those photos share the style of
  its training photos and did not show this.

v1.1.0 was trained with real shop and home photos of the three fruits and of 30 look-alike kinds (Packeat training split,
Open Images, iNaturalist, FruitNet, Fruits-360), with partly cut-off fruit added by augmentation (`EDGE_CUT`). The code that
built the lists is in `code/lookalike/`, the scoring and the selection rule in `code/eval/round41/`.

| Packeat test (2,316 photos) | v1.0.0 | v1.0.1 | **v1.1.0** |
| --- | --- | --- | --- |
| Real apples, tomatoes, bananas named right (303) | 231 | 40 | **295** (97.4%) |
| Look-alikes answered "none" (2,013) | 3 | 2,012 | **1,909** (94.8%) |
| All photos right (2,316) | 234 | 2,052 | **2,204** (95.2%) |

Exact paired McNemar tests, v1.1.0 against v1.0.1: real fruit 255 against 0 photos only one got right (p < 1e-70);
look-alikes 1 against 104 (p < 1e-29; v1.0.1 rejects more, by rejecting nearly everything); all photos 256 against 104
(p < 1e-15). Against v1.0.0: real fruit p < 1e-13, look-alikes p < 1e-300. Per photo answers: `test_sets/test_packeat.csv`.

**What got worse.** On the 2,210 benchmark fruit photos fruit naming is 2,192 right instead of 2,199 (against v1.0.0 and
v1.0.1 the same 2,199; paired tests p = 0.12 against v1.0.0 and p = 0.039 against v1.0.1): 4 of 304 apples, 6 of 721
ParsaVictor tomatoes, 6 of 80 cut-off and 2 of 80 small-in-frame bananas are named wrong, mostly "none". Some two-pass results moved down by 0.3 to
1.3 points (apple 94.4% to 93.4%, ParsaVictor 88.5% to 88.2%, banana small in frame 87.5% to 86.3%, banana cut off 82.5% to
81.3%); the stage step is unchanged. 2 of 91 photos without fruit are now called "apple". Among the look-alikes, lemons
(88 of 102 rejected), tangerines (90 of 100) and pomelos (92 of 100) are the weakest, mostly called "tomato"; nectarines are
still called "apple" in 25 of 102 photos. The Fruits-360 studio test is not independent of the new training data and is not
reported.

**Read these numbers with three cautions.**
- I chose the extra training classes after seeing which look-alikes an intermediate version got wrong on this same Packeat
  test (training photos only; no test photo or photographed sample is in the training data, checked by file, sample id and
  perceptual hash). The test is therefore not fully independent of the design; it is cleaner as a comparison with v1.0.0 and
  v1.0.1 than as an absolute score.
- The add-on was selected on validation data; it first failed my selection rule because the scorer stopped answers at 30
  tokens, and this version writes longer JSON (about 33 to 36 tokens, at most 57 seen). Re-scored at 64 tokens (the limit my
  app uses) it passed. I made that change after seeing the 30-token scores. **Give the fruit-naming request at least 64
  tokens**; `code/eval/two_pass_v7.py` now does.
- Packeat photos show packed produce photographed in shops and homes by many people; other places, lighting and phones will
  differ.

**Earlier versions.** v1.0.1 (28 November 2026): fruit naming retrained with 1,500 photos of everyday objects and other
produce as "none" after a photo of a desktop computer came back as "apple" (on 300 new non-fruit photos "none" rose from 152
to 299). v1.0.0 (21 November 2026): first release. The old files are in the git history and the tags.

## Intended use

Grading the ripeness of a single banana, apple or tomato in a photo (offline
apps, study and research). Not for food-safety or spoilage decisions, not for
commercial grading (the add-ons are non-commercial), and not for other fruits.
Details and limitations: the [model card](https://huggingface.co/timo6677/qwen3.5-0.8b-fruit-ripeness-lora).

## How to cite

See `CITATION.cff` (GitHub shows a "Cite this repository" button). The current
version is v1.1.0 (5 December 2026, new fruit-naming add-on). DOI for all
versions, which always points to the newest one:
[10.5281/zenodo.24417896](https://doi.org/10.5281/zenodo.24417896); DOI for v1.0.1:
[10.5281/zenodo.24626620](https://doi.org/10.5281/zenodo.24626620); DOI for v1.0.0:
[10.5281/zenodo.24417897](https://doi.org/10.5281/zenodo.24417897). DOI for v1.1.0: [10.5281/zenodo.24868043](https://doi.org/10.5281/zenodo.24868043). Please also cite the
datasets listed at the end of `REPORT.md`.

## What is here

| Folder | Content |
| --- | --- |
| `code/qwen_tune/` | LoRA training (`train_lora_v6.py`, with `NEG_EXTRA` for extra non-fruit photos and `EDGE_CUT` for partly cut-off fruit), prompts and request code (`v6_common.py`), stage scorer, fruit-naming scorer, GGUF conversion |
| `code/crops/` | cutting the apple and tomato fruit crops from the original photos |
| `code/data_prep/` | the banana split file, the ParsaVictor train and validation samples with the near-copy filter, the small-in-frame validation set, the non-fruit photos for fruit naming (`build_neg_r39.py`) and their test list (`export_nonfruit_r39_list.py`) |
| `code/robustness/` | how the banana robustness test sets were made (the images themselves are not published) |
| `code/lookalike/` | the scripts that built the v1.1.0 look-alike training and validation lists and the Packeat test list (iNaturalist, Open Images, Packeat, FruitNet, Fruits-360, the perceptual-hash duplicate checks, the round 41 hard-example mining); its README says which steps were done by hand |
| `code/eval/` | the two-pass test (`two_pass_v7.py`, pass 1 allows 64 tokens) and its scorer |
| `code/eval/round41/` | scoring, epoch choice and test report of the v1.1.0 fruit-naming add-on; its README has the validation sets, the selection rule and the 30 against 64 token issue |
| `code/metrics/` | `full_metrics.py`: accuracy with 95% range, balanced accuracy, per-stage and macro F1 with bootstrap range, MAE and MSE in stages, quadratic weighted kappa, confusion matrix |
| `code/compare/` | running the public models on my test photos and the paired comparison; pinned model revisions in its README |
| `code/export_test_lists.py` | writes `test_sets/` from the local lists (dataset-relative paths only) |
| `test_sets/` | every test photo: dataset, file (relative to the dataset), crop box where a crop was used, label, SHA256 of the photo I scored. `answers_two_pass.csv` has my answer for every photo; `test_negatives.csv` lists the 91 photos without a supported fruit by number and SHA256 (not published). `test_nonfruit_r39.csv` lists the 300 non-fruit test photos (source dataset, photo id, object box, licence of the photo, SHA256, my answers of v1.0.0 and v1.0.1 ("round 33", "round 39")). `test_packeat.csv` lists the 2,316 Packeat test photos (file within the Packeat test split, class, expected answer, sample id, answers of v1.0.0, v1.0.1 and v1.1.0). The two-pass answers in `answers_two_pass.csv` are v1.1.0's; `answers_two_pass_v1.0.1.csv` has v1.0.1's |
| `attribution/` | per-photo credit lists (licence, author or observer, source page) of the 1,017 iNaturalist and 1,875 Open Images photos used to train v1.1.0 |
| `results/` | see below |

`results/`:

| File | Content |
| --- | --- |
| `rounds_clean.csv` | every epoch of every round (29-35), validation and test, full metrics |
| `rounds_clean_pass1.csv` | fruit-naming validation for every epoch |
| `rounds_r36.csv` | the final tomato round (validation and test) |
| `final_two_pass.csv` | the final two-pass run (v1.1.0, fruit naming round 41 epoch 4, pass 1 at 64 tokens): the numbers in the tables above. `final_two_pass_v1.0.1.csv` is the same for v1.0.1 (round 39) |
| `rounds_r41_64.csv` | round 41: fruit-naming validation for every epoch, scored at 64 tokens (the scoring the choice was based on), and the v1.1.0 two-pass run |
| `packeat_test_summary.csv` | the Packeat test per class and per group: photos and right answers of v1.0.0, v1.0.1 and v1.1.0 |
| `rounds_r39_pass1.csv`, `rounds_e2e_r39.csv` | round 39: fruit-naming validation for every epoch (and the 300 non-fruit validation photos); the two-pass run with the round 33 and the round 39 naming add-on side by side |
| `rounds_base.csv`, `fruit_naming.csv` | the plain model without add-ons; fruit naming, plain model vs the add-ons (rounds 33 and 39) |
| `public_models_vs_this_model.csv` | the 9 public models vs this model's two-pass answers (v1.1.0) on the same photos, with exact McNemar tests. `public_models_vs_v1.0.1.csv` is the same against v1.0.1 |
| `compare.csv` | full metrics of the public models |
| `picks_clean.json`, `picks_r36.json`, `picks_provenance.csv` | the epoch choices, made on validation only, with how many seconds before the first test result each was written |
| `scoring_fault_check.csv` | answers changed by llama-server's prompt cache (see below) |

## Reproducing

Run order:

1. Download the datasets (citations and links at the end of REPORT.md) and the
   base model [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
2. `pip install -r code/qwen_tune/requirements.txt`
3. Set the paths (see the top of `code/qwen_tune/paths.py`):
   `RIPENESS_TRAINING_DIR`, `BANANA_SPLITS`, `RIPENESS_BANANA_DATASET`,
   `RIPENESS_QWEN_BASE`, `RIPENESS_LLAMA_CPP`. The prompts in
   `code/qwen_tune/v6_common.py` must be kept word for word. (The published
   add-ons were trained with a first prompt sentence a few words longer; all
   test numbers use the prompts in this file, and the change moved 11 of 2,301
   test answers, none significantly.)
4. Make the crops and splits: `code/crops/prep_apple_mendeley.py`,
   `code/crops/prep_tomato_openfield.py`, then the scripts in `code/data_prep/`
   (see its README for arguments and seeds). For fruit naming also run
   `code/data_prep/build_neg_r39.py` (non-fruit photos, needs the COCO 2017 and
   Open Images V7 files and Fruits-360, see the top of the script) and, for v1.1.0,
   the look-alike lists of `code/lookalike/` (see its README for the order and for the steps I did by hand).
5. Train each add-on and convert it to GGUF, for example the final tomato add-on:

   ```bash
   cd code/qwen_tune
   LOWRES=1 EPOCHS=6 EXTRA_TRAIN=parsa_train_r36/extra_train.csv OUT=runs/tomato python train_lora_v6.py tomato
   python lora_convert_v6.py runs/tomato/ep4 runs/tomato/ep4/ep4.gguf
   ```

   Settings of the final add-ons:

   | Add-on | Settings | Epoch |
   | --- | --- | --- |
   | Fruit naming (v1.1.0) | `pass1`, LOWRES=1 PARTIAL=1 EDGE_CUT=0.2 EPOCHS=5, 13,054 rows of look-alike and real-fruit photos as EXTRA_TRAIN (`pass1_extra_r41b.csv`, see `code/lookalike/README.md`), 1,500 non-fruit photos as NEG_EXTRA (`neg_train_r39.csv`: the `train` rows of `manifest_r39.csv`, see `code/data_prep/README.md`); 21,097 rows in all | 4 |
   | Fruit naming (v1.0.1, replaced) | `pass1`, LOWRES=1 PARTIAL=1 EPOCHS=6, 1,200 ParsaVictor crops as EXTRA_TRAIN, 1,500 non-fruit photos as NEG_EXTRA | 6 |
   | Banana | RANK=32 LOWRES=1 EPOCHS=10 | 10 |
   | Apple | defaults, EPOCHS=8 | 6 |
   | Tomato | LOWRES=1 EPOCHS=6, 6,000 ParsaVictor crops as EXTRA_TRAIN | 4 |

   The fruit-naming training set (fruit photos, background patches and
   generated images as "none", darkened or blurred fruit as "unclear", and with
   `NEG_EXTRA` the 1,500 extra non-fruit photos as "none") is built inside
   `train_lora_v6.py` (`load_rows`); with `EDGE_CUT` 20% of the banana, apple and tomato photos are moved 25-45% past a
   frame edge. The first release (round 33, epoch 4) was trained without `NEG_EXTRA` and without `EDGE_CUT`.
6. Score every epoch on validation (`score_stage_v6.py`, `pass1_v6.py`; for the v1.1.0
   fruit-naming add-on `code/eval/round41/r41_score.py` at 64 tokens), choose the epoch, then run the
   tests once.
7. Serve the four add-ons with `llama-server` and run `code/eval/two_pass_v7.py`
   and `code/eval/score_two_pass_v7.py`. Pass 1 needs `max_tokens` 64: the v1.1.0 add-on writes about 33 to 36 tokens, and a
   limit of 30 cuts some answers off.
8. Optional: `code/compare/predict.py` and `compare_public_models.py` for the
   public-model comparison.

**Important when scoring several add-ons on one llama-server:** send
`"cache_prompt": false` (done in `v6_common.ask`). llama-server reuses the
cached start of the prompt from the previous request even when that request
used another add-on; in my tests this changed up to 16 of 447 answers
(`results/scoring_fault_check.csv`).

## Licences

- Code: Apache 2.0 (`LICENSE`). To cite this work, see `CITATION.cff`.
- Add-ons: CC BY-NC 4.0 (the apple training data is marked non-commercial).
- Test lists point to the original datasets; no dataset photos are included.
  Dataset licences and citations are in REPORT.md. The look-alike and non-fruit
  photos used for fruit naming are CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA and CC0
  licensed photos from COCO, Open Images, Fruits-360, Packeat, FruitNet and
  iNaturalist (licence per photo in the test list, or credited per photo in
  `attribution/` for the 1,017 iNaturalist and 1,875 Open Images photos of v1.1.0).
- Licence mix of the 1,500 non-fruit training photos from v1.0.1: 1,117 are
  CC BY, 77 CC BY-NC, 140 CC BY-SA (51 from COCO, 89 from Fruits-360) and 166
  CC BY-NC-SA. v1.1.0 adds 1,373 more ShareAlike photos (1,358 from Fruits-360,
  CC BY-SA 4.0, and 15 from iNaturalist), so the fruit-naming add-on was trained
  with 1,679 ShareAlike photos in all (306 + 1,373). No photo is included in this
  repository or in the add-on file. Whether a trained add-on counts as an
  adaptation of its training photos is not settled, and I am not a lawyer. If it
  does, the ShareAlike terms of those photos would not fit CC BY-NC 4.0. The
  add-on stays CC BY-NC 4.0 for now; a retrain without the ShareAlike photos
  would remove the question and has not been done.
