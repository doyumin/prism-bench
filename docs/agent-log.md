# Agent log

Who did what with AI assistance. Every Astra use is listed, as the operator asked.

## Astra uses

None.

## Milestone A

| Role | Agent | Work |
|---|---|---|
| Lead | Claude Opus 5.5 | Contracts (`types`, `config`, `schema.sql`, provider errors), design, final review |
| Implementation | GPT-6.2 Sol | Storage, scheduler, manifest, executor, providers and their tests |
| Implementation | Claude Sonnet 5.5 | Dataset validation, prompts, scoring, synthetic sample and their tests |
| Implementation | Claude Sonnet 5.5 | CLI, exports, README, acceptance tests |

Review: the lead reviewed all code except the CLI, export and test files line by line; those were
checked through their behaviour. Sol was not used as a reviewer.

## Milestone A+ (started 2026-12-21, no dashboard because of the deadline)

| Role | Agent | Work |
|---|---|---|
| Implementation | GPT-6.2 Sol | `prism analyze`: statistics, charts, HTML report |
| Drafting | Claude Sonnet 5.5 | Draft study items and translations, for human review |
| Lead | Claude Opus 5.5 | Analysis plan, code review of the statistics |
| Item pre-check | GPT-6.2 Sol | At the operator's request: solved the 50 drafts blind (all matched the keys), marked what a human should look at. The lead applied 8 wording fixes. This is not a human review |
| Drafting | Claude Sonnet 5.5 | 30 harder candidate items after the first calibration showed a ceiling |
| Item pre-check | GPT-6.2 Sol | Same blind check on the 30 candidates; 8 items reworded. Blind answers differed from the key on two items: one real ambiguity, one slip by the checker |
| Implementation | GPT-6.2 Sol | Scorer version 2 (next-line and boxed answers, strict-format sensitivity) |
| Implementation | GPT-6.2 Sol | LM Studio diagnosis of context errors and EXAONE output; Windows guide |
| Implementation | GPT-6.2 Sol | Final dataset build script and selection record |
| Lead | Claude Opus 5.5 | Item selection, freeze, main run, one-command Windows setup, supplement operations |

Astra was not used.
