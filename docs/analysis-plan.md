# Analysis plan (frozen on 2026-12-21, before the main run started)

Written before any main-run result exists. Changes after the main run starts are "exploratory".

- **Score of a trial:** 1 if the final correctness is `correct`, otherwise 0, over `completed` trials.
  Unresolved, malformed, empty and truncated answers score 0 (strict measure), even if a reviewer accepts their
  content. `reviewed_semantic` reports the final decision without the format rule, as a sensitivity check.
- **Technical failures, timeouts, context errors:** outside the denominator, always reported as
  coverage per model and language. Sensitivity: also report the result with them scored 0.
- **Unit of analysis:** the item, or its `item_group` for related variants. Repeats are averaged per
  item first; they are not independent samples.
- **Weights:** equal per item within a category; equal per category in the overall figure.
- **Matched sets:** a model's language comparison uses only items with at least one completed trial
  in every language. Dropped items are listed.
- **Intervals:** 95% percentile bootstrap, 10,000 resamples of item groups within category, keeping all
  languages, repeats and models of a group together. Seed 20261221.
- **Primary (E1):** the three pairwise language differences (ko-en, ja-en, ko-ja) in overall accuracy per
  model, in percentage points; two-sided paired sign-flip permutation test on group means, Holm
  correction over the three pairs within a model.
- **E1 by category, E2, and everything else:** estimates with intervals, labelled exploratory, no
  confirmatory p-values. The max-min gap is reported with the actual accuracies. It is biased upwards
  in small samples, because it is a maximum of noisy values.
- **E2:** difference in each pairwise language gap between model sizes of one family, on the same items.
- **Not claimed:** causes, equality from a non-significant result, separate input- and
  output-language effects, or generalisation to other models or languages.

## Item selection (written before the calibration run, 2026-12-21)

The 50 drafted items (10 per category) are run once per language on Gemma 4 E4B with stage `pilot`.
Calibration answers are never merged with main-run answers.

1. An item the human reviewer rejects, or whose translation cannot be fixed and approved, is removed.
2. The target is the same number of items in every category: 8, or fewer if a category has fewer left.
   If the measured speed allows the full set before the deadline, every approved item is kept, step 3
   is skipped, and categories may differ in size (each still has equal weight).
3. If a category has too many items, remove in this order until the target is met:
   a. items answered correctly in all three languages (they cannot show a difference);
   b. items answered incorrectly in all three languages;
   c. the rest. Within each step, order by SHA-256 of the item id, lowest first.
4. The direction of any language difference is never used. All-correct and all-wrong are the only
   accuracy facts looked at.
5. An all-wrong item is checked by hand for a faulty question or key. A fixed item needs a new review.

Consequences to report: absolute accuracy after step 3 is not an estimate for reasoning tasks in general,
items were tuned on one of the tested models, and dropping items without a difference can make
language gaps larger in size than in the full set, though not favour a particular language.

### Amendment, 2026-12-21, after the calibration run and before any new item or main run

Calibration (E4B, 50 items x 3 languages, 150 trials, max_tokens 4096): 133 correct. Of the other 17,
11 were cut off by max_tokens, 4 lacked a usable FINAL line and 2 were wrong. So (a) the items are too
easy for E4B, and (b) the length limit, not reasoning, caused most failures. Changes:

1. max_tokens becomes 8192 and the context length 16384, for every model.
2. 30 harder candidates (6 per category) are drafted. They, and the existing items that were not correct
   in all three languages, are run once per language on E4B with the new limit.
3. The final set has the same number of items per category: 10, or 8 if the overnight time or the review
   does not allow 10. Within a category, approved items are taken in this order: first those not correct
   in all three languages, then the rest; ties by SHA-256 of the item id, lowest first.
   For this step only, a right answer without the FINAL line counts as correct.
4. Steps 1, 4 and 5 above still apply: human approval is required, all-wrong items are checked by hand,
   and the direction of a language difference is never looked at.

## Freeze, 2026-12-21, before the first main-run request

- Data: `datasets/main-v1` 1.0.0, 50 items, 10 per category. Prompts: `configs/prompts/v1.0.yaml`.
- Models (primary, E1 and E2): Gemma 4 E2B and E4B, MLX 4bit, on one Mac mini. 3 repeats, 450 trials each.
  The 12B model was dropped before the main run because 5 to 7 of 30 easy pilot answers never finished;
  accuracy was not the reason.
- Settings: `configs/main/`. Temperature 0.4, top_p 0.95, top_k 64, max_tokens 8192, reasoning on,
  repeat_penalty 1.0 and min_p 0 sent explicitly (the pilots left these two to the backend's defaults),
  context 36864 so that four full-length answers fit at once.
- Scorer version 2: the FINAL line decides; without any FINAL line, a single clear \boxed{} answer in a
  complete response is graded. Accuracy with a proper FINAL line only is reported as a sensitivity check.
- Reported besides accuracy, exploratory: share of proper FINAL lines, truncation, output length and the
  language of the reasoning text, per model and prompt language.
- Supplement (language-oriented models, about 8B, GGUF Q4_K_M) is a separate, exploratory experiment. Its
  size is fixed from measured speed before its first main-stage request; its results are not pooled with Gemma.

## Supplement fixed, 2026-12-21, before its first request on the main items

- Question: do models built mainly for one language show a different language pattern? Exploratory only.
- Models, all about 8B, GGUF Q4_K_M: Qwen3-8B (multilingual reference), EXAONE-Deep-7.8B (Korean/English),
  Qwen3-Swallow-8B-RL (Japanese/English), Olmo-3-7B-Think (English).
- All 50 items, 3 languages, **1 repeat**: 150 trials per model, 600 in total. Size chosen from synthetic
  smoke runs (12 trials each: 142, 223, 79 and 665 seconds) so that it finishes overnight; accuracy was not a reason.
- Order: Qwen3, EXAONE, Swallow, Olmo. If the deadline stops the run, unfinished models are reported as
  incomplete and not compared.
- Settings: `configs/supplement/`, one Windows PC (Radeon RX 9060 XT). Same prompts and scorer as the main run,
  but temperature 0.6, another machine, runtime and quantisation, so numbers are not compared with Gemma directly.
- Reported: accuracy per language with intervals, the paired differences without confirmatory p-values, the share
  of proper FINAL lines, and answers in the wrong language. With one repeat, no consistency measure.
- The main run had finished, and its language results had been computed, when this section was written.

### Change during the supplement, 2026-12-22 00:05, for speed only

Qwen3 slowed from about 40 to 13 tokens/s per answer once the KV cache shared by the two slots filled up. The run
was paused after 80 of its 150 answers and resumed with one separate cache per slot (10,240 tokens each, still
enough for a prompt plus 8,192 output tokens). Prompts, sampling and scoring did not change. The other three
models use separate caches from their first answer. No accuracy figure was looked at before the change.

### Change during the supplement, 2026-12-22 03:45: Olmo moved to the Mac mini

At the measured pace Olmo would have finished on Windows around 13:00, after the deadline. It had no answers yet,
so all 150 run on the Mac mini instead (Metal, same GGUF file, sampling and slots; own database
`artifacts/supp-mac.db`). Language comparisons within Olmo are unaffected; comparing Olmo with the other three
now also mixes two machines.

## Added after all runs, 2026-12-22 (exploratory, decided after seeing the results)

- The operator checked, blinded to the model, the 40 complete main-run answers that the scorer left unresolved:
  33 matched the key, 7 did not. Recorded with `prism review`.
- The operator then suggested accepting an answer when its final line clearly gives a choice. This is a
  "last line" score (`scripts/last_line_scores.py`): for a complete answer without a FINAL line, the last
  line is graded after removing an answer phrase; a FINAL line inside LaTeX text (`\text{FINAL: } 47`,
  written mostly by Swallow) is unwrapped. It agreed with all 40 human decisions.
- It is reported next to the frozen strict score, never in its place. Truncated answers stay 0 in both.
