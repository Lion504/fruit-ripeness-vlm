# Round 41: validation, epoch choice and test of the v1.1.0 fruit-naming add-on

Three scripts, cleaned copies of the ones I ran (absolute paths replaced by environment variables):

| Script | Job |
| --- | --- |
| `r41_score.py MODE OUT_DIR ENDPOINT N_ADAPTERS NAME=ID ...` | pass-1 (fruit naming) answers of several add-ons loaded on one `llama-server`, for the validation sets (`MODE val`) or the test sets (`MODE test`). Every request lists all add-ons (scale 1 for the one scored, 0 for the others), `cache_prompt` is false, temperature 0, **`max_tokens` 64**. Writes `rows.json` and one `results_<NAME>.jsonl` per add-on |
| `r41_choose.py SCORE_DIR PICKS_JSON CSV` | validation table, epoch choice and the adoption decision under the rule below; refuses to overwrite an existing picks file; appends the rows to a metrics csv (`results/rounds_r41_64.csv`) |
| `r41_report.py TEST_DIR E2E_R41_DIR E2E_R40_DIR E2E_PUBLISHED_DIR CHOSEN_NAME` | test report: Packeat table per class, studio table, fruit naming per set, the two-pass comparison, and exact McNemar tests |

Environment for `r41_score.py`: `LOOKALIKE_ROOT` (the project folder, see `code/lookalike/README.md`), and for `MODE test`
also `NEGATIVES_JSON` and `NEGATIVES_ROOTS` (as for `two_pass_v7.py`), `TEST_LISTS_DIR`, `NEG_R39_TEST_JSON` (the list of the
300 non-fruit test photos) and optionally `EXTRA_PHOTO` (one extra photo that is not published).

## Validation sets (never test photos)

| Name | Photos | What |
| --- | --- | --- |
| `p1_val_r29` | 846 | the fruit-naming validation set used since round 29 (apple, banana, tomato, none, unclear) |
| `parsa_val300` | 300 | ParsaVictor tomato validation crops |
| `banana_val_new` | 370 | validation bananas of the added banana datasets (BananaID and Banana Prata Catarina) |
| `val_lookalike` | 769 | look-alike photos (Open Images, iNaturalist, FruitNet, Fruits-360 studio) held out by photographer, date or frame block, plus studio controls |
| `val_packeat_r41` | 1,228 | Packeat training-split photos from held-out samples (340 real apple, tomato, banana; 888 look-alikes), more samples for the weak classes |
| `val_cut_r41` | 1,140 | cut-off versions of the banana (423), apple (302) and tomato (415) validation photos, moved 30-40% past a frame edge |

The first three come from the unpublished list `p1_val_v7.json`. A right answer is the expected fruit, or "none" or
"unclear" for an expected "none". The lists are built by the scripts in `code/lookalike/`.

## Selection rule (fixed before any score was seen)

- **Score:** the mean of six validation accuracies: `p1_val_r29`, `parsa_val300`, `banana_val_new`, `val_lookalike`,
  `val_packeat_r41` and `val_cut_r41`. The best epoch wins; an epoch within 0.003 of the best counts as a tie and the earliest
  such epoch is chosen.
- **Adopt only if all six hold** against round 40 epoch 5 (same server, same scoring): (1) higher score, (2) `p1_val_r29` not
  more than 0.5 points lower, (3) real-fruit accuracy on `val_packeat_r41` not lower, (4) `val_cut_r41` not lower,
  (5) `banana_val_new` not more than 0.5 points lower, (6) look-alike rejection on `val_packeat_r41` not lower.

No test photo was scored before the choice. The test was run once, after the choice.

## The 30 against 64 token issue (read this before trusting the numbers)

My first validation scorer stopped answers at 30 tokens. The round 41 add-on writes its JSON with extra spaces and line
breaks (about 33 to 36 tokens, at most 57 seen), so from epoch 3 on 63, 90 and 124 answers were cut off, did not parse and
counted as wrong. Under the rule as fixed, scored at 30 tokens, no epoch beat round 40 epoch 5 and every epoch lost real
fruit: **not adopted**. I use a 64-token limit in practice. Re-asking only the failed photos showed the same answers at 64 and 200
tokens.

I then decided to score every add-on again at 64 tokens. **That decision was made after I had seen the 30-token scores.**
The rule itself, the validation sets and the add-ons were not changed; the 64-token scoring is what `r41_score.py` does. At
64 tokens epoch 4 had the best score (0.9852; round 40 epoch 5: 0.9734) and passed all six conditions, so it was chosen and
tested. Any scorer of this add-on must allow at least 64 tokens (`code/eval/two_pass_v7.py` now uses 64 for pass 1).

## How the test was run

1. Convert epochs 1-5 to GGUF (`code/qwen_tune/lora_convert_v6.py`). Serve epochs 1-5, round 40 epoch 5 and round 33 epoch 4 on
   one `llama-server` (`--lora-init-without-apply`), run `r41_score.py val ...`, then `r41_choose.py`.
2. Once, after the choice: serve the chosen epoch, round 40 epoch 5 and round 33 epoch 4 on one server and run
   `r41_score.py test ...` (Packeat test 2,316 photos, a Fruits-360 studio set of 30 evenly spaced photos per class, the 2,301
   two-pass photos, the 300 non-fruit photos).
3. The two-pass run: `code/eval/two_pass_v7.py` with the chosen epoch as pass 1 and the unchanged banana, apple and tomato
   add-ons, then `code/eval/score_two_pass_v7.py` (`results/final_two_pass.csv`).
4. `r41_report.py` for the tables and McNemar tests (`REPORT.md`, section "Rounds 40 and 41").

The prompts are those in `code/qwen_tune/v6_common.py`.

## Not reported

The Fruits-360 studio test is not independent of the final training data (it trained on 1,358 Fruits-360 `Training` photos of
the same 31 classes, and 23 of the 930 studio test photos have a near-identical neighbouring frame in training), so its
numbers are not reported.
