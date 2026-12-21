# Sample dataset (SYNTHETIC)

This folder holds 10 **synthetic** items (2 per category, in Korean, English and Japanese).
They were written by an AI assistant. They are **only for testing the Prism software**
(schema validation, prompt rendering, scoring, the mock run) and **never for research results**.

- Never report results of this dataset, or of any run made with it, as research findings.
- All items have `review_status: draft`, `source.kind: synthetic` and `synthetic: true`.
  Their answers were worked out by the AI and have not been verified by a human.
- The stage `main` refuses a synthetic dataset.
- None of the items is copied from a published benchmark.

`manifest.json` stores the SHA-256 and the item count of `items.jsonl`. If you edit
`items.jsonl`, update both.
