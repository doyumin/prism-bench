# Analysis plan (draft; frozen before the main run starts)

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
