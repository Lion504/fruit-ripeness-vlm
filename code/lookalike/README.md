# Look-alike data for the fruit-naming add-on (v1.1.0)

These scripts built the extra training photos, the validation lists and the real-world test list of the v1.1.0
fruit-naming add-on: photos of look-alikes (orange, lemon, lime, nectarine, plum, peppers, pear and others, answer
"none") and of real apples, tomatoes and bananas in shop and home photos. They are cleaned copies of the scripts I ran
(absolute paths replaced by arguments or environment variables). No photo is published here; the per-photo credits of the
Open Images and iNaturalist photos are in `attribution/`.

Layout. Most scripts work under one project folder, given as the argument `PROJECT_ROOT` or the environment variable
`LOOKALIKE_ROOT`. Inside it:

```
data/new/lookalike/          lists and downloaded photos (packeat/, packeat_train/, openimages/, inaturalist/, fruitnet/,
                             work/, work_train/, r41_work/, ...)
data/new/fruits360/repo/     Fruits-360 100x100 (Training/ and Test/ folders)
data/p1_val/p1_val_v7.json   the older fruit-naming validation list (not published, see "Not in this repository")
```

The scripts that import `code/qwen_tune` (`v6_common.py`, `score_stage_v6.py`) find it relative to this folder. The training
variables of `code/qwen_tune/paths.py` must be set as for training. `TEST_LISTS_DIR` is the folder with the `*.jsonl` test
lists used by `code/eval/two_pass_v7.py`.

## What is a script, what was done by hand

| Step | Script or hand step |
| --- | --- |
| Download Packeat test split (`test.zip`, `taxonomy.csv`, `variety_classification.csv`, Zenodo record 16901178) | by hand (six ranged `curl` parts started by hand; the commands were not saved). `packeat_join_test_parts.sh` joins the parts |
| Download Packeat train split (16 parts) | `packeat_download_train.sh`, then check the md5 of each part against the Zenodo record and `cat train.zip.0* > train.zip` |
| Download Open Images V7 label files | by hand: the big csv files were streamed with `curl` and piped through `openimages_filter_labels.py` and `openimages_image_info.py` (the exact commands were not saved) |
| Download FruitNet (Mendeley Data b6fftwbr2v, v3) | by hand: zip downloaded and only `Good Quality_Fruits/` lime, orange, guava and pomegranate extracted to `fruitnet/good/<class>/` |
| Download Fruits-360 100x100 | by hand: sparse `git` checkout of commit `bed1c24ee70de1569272de3882fbde88211c08b5` with the 31 `Training/` and `Test/` folders used here |
| 1,024 px copies of large Packeat training photos used in round 40 | by hand / a script I did not keep. `r41_extract.py` does the same for the round 41 photos (long side 1,024 px, Lanczos, JPEG quality 92) |
| Assembling `pass1_extra_r40b.csv` | by hand, no script kept (see below) |
| Capping nectarine to get `pass1_extra_r41b.csv` from `pass1_extra_r41.csv` | by hand, no script kept (see below) |

## Scripts, in the order I ran them

### A. Test list and leak-check hashes

| # | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 1 | `packeat_select_test.py META_CSV TEST_ZIP OUT_DIR [PER_GROUP=100]` | `variety_classification.csv`, `test.zip` | `OUT_DIR/<group>/<sample>_<file>.jpg`, `packeat_selected.csv`, `packeat_sample_ids.json`. Test split only, spoiled and for-cropping photos left out, whole samples (layouts) kept together, round robin over varieties: 20 look-alike groups of about 100 photos plus real apple, tomato and banana |
| 2 | `list_benchmark_test_photos.py OUT_TXT` | the benchmark test splits and `TEST_LISTS_DIR` | a list of every benchmark test photo path |
| 3 | `dhash.py LIST OUT_TSV` | a list of paths | 64-bit difference hash per photo (`hash<TAB>path`). Used for `work/existing_test_hash.tsv`, `work_train/exist_hash.tsv` and `work_train/pk_test_hash.tsv` (hash of the Packeat test photos from `packeat_selected.csv`) |

### B. Look-alike photos from four sources

| # | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 4 | `openimages_filter_labels.py KIND OUT.csv [MIN_CONFIDENCE] < big.csv` | a streamed Open Images label file | `openimages/labels_human.csv`, `labels_bbox.csv`, `labels_machine.csv`: only the look-alike classes and the classes to exclude (apple, tomato, banana, cherry tomato, plum tomato), human labels with confidence 0.5 or more. The threshold used for the machine labels is not recorded |
| 5 | `openimages_rank_candidates.py DIR` | the three label files | `DIR/cand_rank.csv`: every candidate image per class, human box of 8% of the frame or more first |
| 6 | `openimages_image_info.py IDS_CSV OUT.csv < images.csv` | `cand_rank.csv`, the streamed Open Images image-info file | `DIR/images_info.csv` (licence, author, Flickr page per image) |
| 7 | `openimages_download.py DIR OUT_IMG_DIR 350` | `cand_rank.csv`, `images_info.csv` | photos from the public Open Images bucket (only part of the train images are there; missing ones are skipped and the next candidate is tried), `ATTRIBUTION_openimages.csv` |
| 8 | `inaturalist_download.py OUT_DIR 200` | the public iNaturalist API (research grade, licence CC0, CC BY, CC BY-SA or CC BY-NC, one photo per observation, at most 8 per observer, one request per 1.1 s) | 200 photos per taxon for persimmon, cherry, plantain, quince, apricot and plum, `ATTRIBUTION_inaturalist.csv` |
| 9 | (by hand) FruitNet and Fruits-360 as in the table above | | |

### C. Packeat training and validation photos

| # | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 10 | `packeat_select_train.py META_CSV OUT_JSON` | `variety_classification.csv` | `work_train/sel.json`: train split only, 85/15 train/validation split by sample id (layout), stratified by class and variety, caps per class |
| 11 | `packeat_download_train.sh`, then join the parts | | `packeat_train/train.zip` |
| 12 | `packeat_build_train.py PROJECT_ROOT` | `sel.json`, `train.zip`, the Packeat test sample ids, `work_train/pk_test_hash.tsv`, `work_train/exist_hash.tsv` | `packeat_train_pos.csv` (real apples, tomatoes, bananas), `packeat_train_none.csv` (look-alikes), `val_packeat.jsonl`, `packeat_train_counts.txt`. Drops any photo within 4 bits of a Packeat test or benchmark test photo and any near-copy within the split |

### D. The round 40 lists

| # | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 13 | `build_lookalike_lists.py PROJECT_ROOT` | Open Images and iNaturalist attribution files and photos, FruitNet `good/`, Fruits-360 `Training/`, `packeat/packeat_selected.csv`, `work/existing_test_hash.tsv` | `train_none.csv` (4,609 look-alikes as "none"), `train_studio_positive.csv` (358 studio apples, tomatoes, bananas), `val_lookalike.jsonl` (769 validation photos split by photographer, date or frame block), `test_packeat.jsonl` (the 2,316 Packeat test photos), `counts_summary.txt`. Near-duplicates (4 bits) are removed against the Packeat test, the benchmark tests, within each source and across sources |
| 14 | (by hand) | `train_none.csv`, `train_studio_positive.csv`, `packeat_train_pos.csv`, `packeat_train_none.csv` and 1,200 ParsaVictor tomato crops | `pass1_extra_r40b.csv` |

`pass1_extra_r40b.csv` (9,457 rows: 1,200 ParsaVictor tomatoes, 4,609 look-alikes, 358 studio photos, 2,100 real Packeat
photos and 1,190 Packeat look-alikes) is exactly the four lists above plus the 1,200 ParsaVictor crops, with the path of
3,213 large Packeat photos replaced by their 1,024 px copy. I checked that composition by comparing the files; I did not
keep the step that assembled it as a script, so I do not provide one.

### E. The round 41 lists (`r41_*`)

Round 41 used the round 40 list, mined hard examples from training photos only, and added photos from the Packeat
training split. No test photo is used. Order:

| # | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 15 | `r41_split.py META_CSV SEL_JSON OUT_JSON` | `variety_classification.csv`, `sel.json` | rebuilds the round 40 train/validation sample split (same seed), checks it against `sel.json`, lists all non-spoiled Packeat training photos of the weak classes: `r41_work/r41_pool.json` |
| 16 | `r41_extract.sh` (calls `r41_extract.py`) | the 16 train parts, `r41_pool.json` | the pool photos, 1,024 px copies, hashes: `r41_work/r41_pool_x.json` |
| 17 | `r41_test_photo_list.py OUT_TXT`, then `dhash.py` | every known test photo (Packeat test, all Fruits-360 `Test/` folders, benchmark lists, non-fruit test) | `r41_work/r41_test_paths.txt`, `r41_work/r41_test_hash.tsv` |
| 18 | `r41_mine_rows.py` | pool, test hashes, `pass1_extra_r40b.csv` | `r41_pool_clean.json` (no Packeat test sample id, no near-copy of a test photo), `r41_mine_rows.jsonl` (23,035 training photos), `r41_inr40b.json` |
| 19 | `r41_mine.sh` (calls `r41_score_rows.py`) | the round 40 epoch 5, round 33 epoch 4 and round 39 epoch 6 add-ons on one `llama-server`; scores round 40 on all mining rows | `r41_mine_results.jsonl`. 2,237 are wrong (hard examples) |
| 20 | `r41_valcut.py OUT_DIR OUT_JSONL` | validation photos only (banana split `val`, apple and tomato `val` crops) | 1,140 cut-off validation photos: each moved 30-40% past a random frame edge and filled with a plain colour or a validation-range background patch (seed 41), `r41_work/r41_val_cut_all.jsonl` |
| 21 | `r41_build.py` | mining results, pool, `r40b` list, the older validation lists, the cut photos | `pass1_extra_r41.csv`, `val_packeat_r41.jsonl` (1,228), `val_cut_r41.jsonl` (1,140), `r41_hard_examples.jsonl`, `r41_counts.txt`. Up to 200 more training photos for each weak look-alike (nectarine, plum, lime, red pepper, apricot, pear, tangerine), 407 real tomatoes, 169 real apples, a second copy of every hard example; validation additions only from validation-split samples. Near-duplicate checks against all test photos (4 bits), validation against training, within a split (2 bits) |
| 22 | `r41_check.py` | the built lists | leak checks: sample ids of the new training rows against validation and Packeat test ids, missing files, copies per path |
| 23 | (by hand) | `pass1_extra_r41.csv` | `pass1_extra_r41b.csv` |

`pass1_extra_r41b.csv` (13,054 rows; with the earlier fruit-naming rows and the 1,500 round 39 non-fruit photos the
training set has 21,097 rows) is `pass1_extra_r41.csv` (14,346 rows) with 1,292 nectarine rows removed (the rows are otherwise identical and in the
same order), so that nectarine has at most 400 new photos (860 rows in all) and real apples are not pushed toward "none".
I did not keep the step that removed them as a script, so I do not provide one.

Training command of the final add-on (see also the main `README.md`):

```bash
cd code/qwen_tune
LOWRES=1 PARTIAL=1 EDGE_CUT=0.2 EPOCHS=5 EXTRA_TRAIN=pass1_extra_r41b.csv NEG_EXTRA=neg_train_r39.csv OUT=runs/r41_pass1 python train_lora_v6.py pass1
```

This is the command I ran (with absolute paths); 5 epochs, epoch 4 was chosen (see `code/eval/round41/README.md`). The
`EXTRA_TRAIN` list holds absolute paths on my training machine; rebuild it from the lists above for your own folders.

### F. Scoring

`packeat_score.py` scored the v1.0.0 and v1.0.1 add-ons on the Packeat test (max_tokens 30). Everything for v1.1.0
(validation, test, the two-pass run) is in `code/eval/round41/`.

## Not in this repository

- `data/p1_val/p1_val_v7.json`, the fruit-naming validation list of rounds 29-39 (846 photos in 3 groups; the
  `p1_val_r29`, `parsa_val300` and `banana_val_new` groups). It is read by `r41_build.py` and `code/eval/round41/r41_score.py`.
- The scripts of the first Open Images attempt (a first selection that turned out to be mostly missing from the public
  bucket, replaced by `openimages_rank_candidates.py` and `openimages_download.py`; images already downloaded by it were
  reused), small helper and diagnostic scripts (a contact-sheet maker, availability checks, a one-time rewrite of the
  attribution paths) and a sanity check of the round 41 mining setup.
- The downloaded photos and all lists that hold local paths. `test_sets/test_packeat.csv` and `attribution/` are the
  published, path-free versions.
