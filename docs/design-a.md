# Milestone A design contract

`SPEC.md` is the authority. This file fixes the interfaces and the integrity rules between modules.
Contract files (`types.py`, `config.py`, `schema.sql`, `providers/base.py`) are owned by the lead.
If one seems wrong, report it; do not change it.

Out of scope for A: statistics, bootstrap, charts, dashboard, model load/unload, plugins.

## Integrity rules

1. A trial is `(run, model, item, language, repeat)`; an attempt is one HTTP request for it.
   Attempts, results, grades and reviews are append-only.
2. A finished response is never requested again: not for a wrong answer, a bad format, an empty
   answer or `finish_reason=length`. All of these are `completed` trials.
3. Only `TransientError` is retried, at most `max_retries` times. `RequestTimeout` only if
   `retry_timeouts`. Timeouts correlate with long outputs, so they get their own terminal state.
4. `FatalError` halts the run and leaves the trial `pending`. So do `max_consecutive_failures`
   consecutive trials ending in `technical_failure` or `timeout` (a hung server).
5. Each payload holds exactly `[system, user]` plus sampling fields and the seed. It is built once
   when the run is created, stored in `trials.request_json`, and sent unchanged.
6. Seeds come from `trial_seed` (no language or model). They are "requested" seeds; whether the
   backend honours them is not claimed.
7. Order: models in config order; within a model, repeat by repeat (blocks balance slow drift over
   repeats); within a block, by `schedule_rank`. Never use global `random`.
8. A missing metric is `NULL`, never 0. Client-observed times use `time.perf_counter`.
9. Raw text is stored verbatim. Normalisation is only for parsing.
10. No `eval`, no automatic LLM judge, no credentials in the DB, logs, manifest or errors.
11. `resume` uses only the database: items, payloads and manifest were snapshotted.
12. Stage `main` requires a non-synthetic dataset, every selected item reviewed in every requested
    language, a prompt set with status `reviewed`, and no missing translation. Missing translations are an error in every stage.

## Modules

### `dataset.py`
Pydantic models `Item`, `Answer` (discriminated union on `type`), `DatasetManifest`, and:
- `load_dataset(manifest_path) -> Dataset` (`manifest`, `items`, `sha256` of the exact JSONL bytes).
  All problems are collected and raised together as `DatasetError(problems: list[str])`, with line
  numbers.
- `select_items(dataset, config) -> list[Item]`: applies the selection and rules 12. Raises
  `DatasetError`. Unknown selected ids/categories and an empty selection are errors.

Item fields: SPEC section 3 example, plus `subcategory`, `difficulty_rationale`, `synthetic`, `choices`
(`{lang: {label: text}}`), `translations` (`{lang: {status: original|translated|independent,
review_status: draft|reviewed|rejected, provenance, reviewer}}`), `source.revision`,
`source.ai_assistance`, `tags`, `exclusion_reason`.
Categories: `math, logic, linguistic, spatial, commonsense`. Difficulty: `easy, medium, hard`.
`source.kind`: `original | benchmark | synthetic`; `benchmark` requires reference, license, revision.

Answers: `integer {value:int}`, `decimal {value:str, tolerance:str|null}`, `fraction {value:"3/4"}`,
`multiple_choice {value:label}`, `short_text {accepted:{lang:[...]}}`. The numeric kinds take
`accepted_units: {lang:[...]}`. Choices need identical label sets and order across languages, labels
`A..Z`, and the answer label must exist.

Dataset manifest JSON: `name, version, items_file, sha256, synthetic, languages, item_count,
description`. A hash or count mismatch is an error. An item and its manifest must agree on
`synthetic`.

### `prompts.py`
- `load_prompts(path) -> PromptSet` (YAML: `version`, `status`, `system: {lang}`,
  `answer_format: {answer_type: {lang}}`, `choices_heading: {lang}`; plus `sha256` of the file).
- `render_messages(prompt_set, item, language) -> list[dict[str, str]]`: exactly two messages. The
  user message is the prompt, then choices if any, then the answer-format line. The format line
  never reveals accepted units or answers.

### `scoring/`
- `grade_response(item, language, content, finish_reason) -> Grade` in `graders.py`; pure and total.
- `SCORER_VERSION` constant. Any behaviour change bumps it.

Parsing: drop everything up to the last `</think>`; an unclosed `<think>` leaves no answer. NFKC on a
copy. Marker `FINAL` + `:` (also full-width), case-insensitive, optional markdown/LaTeX decoration.
Use the last marker at the start of a line, allowing decoration. In scorer version 2, a marker
with a blank value can take the next nonempty line (`next_line`) unless generation was truncated.
If a complete response has no marker, try the last balanced `\boxed{…}` in visible text
(`boxed_fallback`). Clean simple LaTeX wrappers and spacing, and send joint or ambiguous boxed
answers for review. A boxed choice needs a standalone label or a delimited label with matching
option text. Existing marker formats retain `missing`, `malformed`, `multiple_markers`,
`not_last_line`, `decorated` and `ok`. Only `ok` qualifies for strict format accuracy.

Decision table:

| Situation | correctness | review |
|---|---|---|
| No usable marker or box value | unresolved | yes |
| Numeric value parses | compare exactly (or within tolerance) | no |
| Numeric value with an accepted unit (any language) | compare | no |
| Numeric answer with unknown unit or text, or several numbers | unresolved | yes |
| Choice label in the label set: `B`, `(B)`, `B.`, `B) <that choice's text>` | compare | no |
| Single letter outside the label set | incorrect | no |
| Other choice text | unresolved | yes |
| Short text equals an accepted form (any language) | correct | no |
| Short text otherwise | unresolved (an equivalence may be missing) | yes |

A truncated response with a valid marker is graded normally and keeps `truncated`. Numbers go through
`Fraction`; allow sign, thousands commas in correct groups, decimals, `a/b`, `\frac{a}{b}`; reject
exponents, zero denominators and values over 64 characters (guards against huge-number expansion).

`language.py`: `detect(text, requested) -> (LanguageStatus, detail)` from script counts (Hangul,
kana, Han, Latin) over the visible solution, without marker lines, LaTeX, code and digits. Han with no
kana is `unknown` when Japanese was requested and foreign script otherwise; short text is `unknown`. Languages without a rule are `unknown`. Thresholds are constants.

### `storage.py`
Class `Storage(path)`: synchronous `sqlite3`, WAL, `synchronous=FULL`, foreign keys on, explicit short
transactions. All writes of a run come from one process, guarded by an exclusive `fcntl` lock next to
the DB (`Storage.execution_lock()`); a second executor fails at once. `pause`/`cancel` from another
process write only `runs.control`.

### `runner/`
- `scheduler.py`: `build_schedule(models, item_ids, languages, repeats, scheduler_seed) -> list[TrialKey]`.
- `manifest.py`: `create_run(storage, config_path) -> run_id`. In one transaction, writes the manifest,
  items, models and all trials. The manifest holds: resolved config, dataset and prompt versions and
  hashes, scorer version, item ids, planned count, Prism version, source-tree SHA-256, Python/OS/
  hardware/package versions, sampling fields not sent, and stage/synthetic flags.
  `plan(config_path) -> Plan` shares all of this and does no network or DB work.
- `executor.py`: `async execute(storage, run_id, provider, ...) -> RunStatus`.

Executor: per model group, preflight; compare with that model's first recorded fingerprint and with
`expected_environment` (halt on a mismatch, unless explicitly allowed; record the event); warm up;
then `concurrency` workers. Record the attempt row before sending; result and trial state in one
transaction; grade after that, so a grader bug cannot lose a response. On start: attempts without a
result become `interrupted`, and completed trials without a grade are graded. `pause` and the first
SIGINT/SIGTERM stop dispatch and let in-flight requests settle; a second signal cancels them as
`interrupted`. Interrupted attempts do not use up the retry budget.

### `providers/openai_compatible.py`
Streams `POST /v1/chat/completions` with `stream_options.include_usage`. Reads both
`delta.reasoning` and `delta.reasoning_content`. A response is finished once `finish_reason` has
arrived, even if the usage chunk or `[DONE]` is then lost (rule 2); a stream that ends before that is
`TransientError` with the partial data kept. The deadline covers the whole request.
No environment proxies, no redirects. LM Studio preflight: `GET /api/v1/models`; the model must have a
loaded instance, because the server would otherwise load one silently. LM Studio documents no error
shapes, so the HTTP/error mapping is unverified until the pilot. The selected engine versions come from
the read-only `lms runtime ls` and are part of the fingerprint, so an engine update halts a resume.

A response whose `model` differs from the requested one is `FatalError`: LM Studio answers unknown names
with the loaded model.

### `cli.py`
`validate, plan, pilot, run, status, pause, resume, cancel, rescore, review list|set, export`.
