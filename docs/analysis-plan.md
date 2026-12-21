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
