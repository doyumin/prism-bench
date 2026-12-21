# Prism — Multilingual LLM Benchmark

> One model, many languages.
>
> Project: Prism · Repository name candidate: `prism-bench`  
> Specification v0.1 · 2026-12-21 · Status: experiment design agreed, implementation pending

## 0. Instructions for the coding agent

Build a reproducible, local-first benchmark for a high-school research project investigating multilingual LLM reasoning. Prioritize a working research tool, correctness of experimental measurements, speed, and recoverability over product-level complexity.

- Python is the primary implementation language.
- Use OpenAI-compatible inference endpoints; LM Studio on an Apple Silicon Mac mini (24 GB unified memory) is the initial target.
- Start by inspecting the repository and environment. Do not assume exact LM Studio API features, installed models, or package versions. Verify them against available documentation and runtime capabilities.
- Implement milestone A first. Validate it end to end with a mock provider and then a small local-model pilot before advancing to B.
- Do not launch a full experiment, download large models, incur API fees, expose services publicly, or change system settings without the operator's approval.
- Do not fabricate benchmark questions' provenance, experiment results, citations, or model training-language characteristics.
- Keep pending research choices configurable. Explain material design trade-offs and any departures from this specification to the operator.
- Research integrity is more important than favorable results.

## 1. Research objectives

**Research title (Korean):** 소형 언어 모델의 추론 성능에 입력·출력 언어와 문제 유형이 미치는 영향: 모델 규모에 따른 언어 간 성능 격차를 중심으로

**Primary question:** When semantically equivalent reasoning tasks are presented in different languages, does the accuracy of a local LLM change, and does the difference depend on the type of reasoning task?

**Follow-up question:** Within the same model family, how does model size relate to the accuracy gap between languages?

### Experiment hierarchy

| Stage | Factors varied | Factors held constant |
|---|---|---|
| Pilot | Selected questions, runtime settings, concurrency | Record every condition; not part of main results |
| E1 (A+C) | Prompt/required response language, reasoning category | Model checkpoint, backend, quantization, decoding configuration, matched items |
| E2 (B) | Parameter count, prompt/required response language | Model family where practical, matched items, category composition, backend, quantization, decoding configuration |
| Supplement | Model family or documented language specialization | Comparable parameter counts where practical, identical matched items/settings |
| Supplement | Question's original language and translation status | Compare matched prompts; account for item source and task category |

E1 and E2 form the primary report. Supplementary comparisons are optional if time allows. Model size and family cannot be perfectly isolated in practice: architecture, training data, training compute and post-training may differ.

### Hypotheses to record before the main run

- Accuracy may differ across languages for the same task.
- The magnitude of the difference may depend on reasoning category (especially tasks with heavier natural-language dependence).
- Larger models within a family may have smaller language gaps; do not assume this must occur.
- Multilingual specialization may be associated with smaller gaps; language-specialized models may do relatively better in the corresponding language.
- Original-language effects and translation artifacts may explain some observed differences.
- Languages may differ in token consumption and latency, even for equally correct answers.

These are testable hypotheses, not established findings. Even a null or opposite result is valuable. Treat the input and required output language as a combined condition: this design does not separately identify their individual causal effects.

## 2. Scope and roadmap

| Milestone | Scope | Completion gate |
|---|---|---|
| A / v0.1 | Research-specific CLI runner, dataset, provider, scoring, persistence, exports | Small mock test and a real pilot complete successfully |
| A+ / v0.2 | Research-ready web dashboard, statistics, charts, pause/resume | Main experiment can be configured, monitored, recovered and analyzed |
| B / v0.3 | General-purpose benchmark framework | New languages, datasets, models and graders can be added without changing core runner |
| C / v1.0 | Open-source preparation | Documented install, tests, data/license audit, release packaging |

Immediate target: v0.2. Avoid implementing plugins, authentication platforms, cloud deployment or other release infrastructure prematurely. Public release is a future decision; project/repository name availability has not been verified.

## 3. Experiment dataset

### Languages

Required: Korean (`ko`), English (`en`), Japanese (`ja`). Support extensible language identifiers (BCP 47) so more languages can be added later. Do not require additional languages for the first release.

### Reasoning categories

1. Mathematical: calculations, multi-step quantitative problems, word problems.
2. Logical: deductions, propositional reasoning, constraints, truth/falsehood.
3. Linguistic/contextual: context comprehension, inference, implications.
4. Spatial: relative direction, ordering and position relationships in text.
5. Commonsense: causal/practical reasoning, including the well-known car-wash example and controlled variants.

For the car-wash case, treat the question as a distinct sourced case or create original structurally comparable scenarios with unambiguous intended answers. Record variants as related items; do not claim these are independent evidence. Verify source and permission before importing any benchmark text. Do not use the car-wash case alone to draw a conclusion.

### Sources and balancing

Use a hybrid dataset:
- Existing public benchmark items, with verified source URL, version, original language, and license or other permission for intended use.
- Newly authored and human-verified items, including Korean-, English-, and Japanese-origin items, alongside language-neutral items defined by formal constraints first.
- Generated suggestions may assist authorship, but every accepted item's meaning, answer, and translations must be validated. Keep the record of AI assistance.

Balance origin languages, difficulty levels, and categories as far as feasible. Do not silently substitute item counts after inspecting main-run results. Analyze existing and newly authored datasets separately as well as any prespecified pooled result. A new item is not proof of lack of training-data contamination.

### Translation and validation

- Each item has a stable ID, one underlying task and a canonical answer.
- Provide semantically equivalent natural prompts, without extra hints, across languages. Where choices are used, keep choice labels, order and correct label aligned.
- For existing items, translate from the source; back-translate and compare meaning, constraints, ambiguity and answer. For new items, use both multiple origin languages and language-neutral specifications where appropriate.
- Record which version is original, translated or independently rendered; track source, translation provenance and review status.
- The operator can review Korean, English and Japanese versions. Any materially ambiguous, invalid or unreviewed item should be excluded from the primary run before it starts, with a documented reason.
- Culture-specific or wording-dependent tasks may not translate equivalently. Label them and report separately or exclude them rather than pretending perfect equivalence.
- Prefer objectively gradable items; avoid pure recall when claiming reasoning performance.

### Difficulty

Include easy, medium and hard items, emphasizing items that avoid ceiling/floor effects in small models. Record an initial difficulty rubric, for example reasoning steps and problem complexity. Calibrate using a separate pilot and freeze the difficulty rule/dataset before the main run. If pilot-based difficulty is used, use a separate evaluation sample or held-out runs and document the reference model(s), thresholds and limitations. Do not classify using main-run accuracy.

### Dataset representation (illustrative schema)

Use JSONL and a dataset manifest with version/hash. Example below is an original synthetic example, not a benchmark result or an imported question.

```json
{
  "id": "math-original-0001",
  "item_group": "math-original-0001",
  "category": "math",
  "difficulty": "easy",
  "origin_language": "und",
  "source": {
    "kind": "original",
    "reference": null,
    "license": null
  },
  "prompts": {
    "ko": "3개의 상자에 연필이 각각 4자루씩 있다. 연필은 모두 몇 자루인가?",
    "en": "There are 3 boxes with 4 pencils in each. How many pencils are there in total?",
    "ja": "3つの箱に鉛筆が4本ずつ入っている。鉛筆は全部で何本か。"
  },
  "answer": {"type": "integer", "value": 12},
  "review_status": "draft"
}
```

Production schema should additionally support per-translation provenance/status, multiple choice, allowed equivalents, exact rational or numeric tolerance fields where relevant, reasoning subcategory, source revision, and item grouping for variants. Explicitly mark missing translations; do not silently run incomplete paired items. The runner must validate schemas and reject duplicate IDs, absent answers, invalid choice labels, or missing required reviewed language versions.

## 4. Models and inference environment

### Model selection

Select after inspecting available checkpoints, licenses, model cards, actual memory use and pilot speed. Exact model names and number of models are not fixed.

Desired model groups, subject to availability:
- Multilingual-oriented models.
- General models whose documentation indicates English-dominant training/use.
- Korean-, English- and Japanese-specialized models.

E2 prioritizes distinct sizes within the same model family. Cross-family comparisons use similar parameter counts when feasible. Prefer dense checkpoints of the same architecture family for direct size comparisons; if using MoE, record total and active parameters and do not equate them directly with dense sizes.

Language specialization labels must be justified by model documentation before seeing results. Distinguish a checkpoint advertised as multilingual from actual performance across languages. Do not call English an LLM's native language. Distinguish English-centric general models from explicitly English-targeted adaptations; merge or omit categories if defensible examples are unavailable.

### Environment controls

- Use the same Mac mini, inference backend/engine, and comparable runtime settings for the main comparisons.
- Use the same quantization scheme (not merely the same bit count) where practical. The exact scheme and precision are TBD after pilot; Q4 is an earlier candidate, not a fixed choice.
- Pin and record checkpoint identifier/revision, parameter count, quantization, chat template where accessible, model file identity/hash if practical, inference server/engine version, context length and hardware/OS.
- Prefer loading one model at a time. Keep it loaded across its assigned requests.
- Hold model-specific reasoning mode, temperature, top-p, top-k (if available), stop conditions, penalties and context settings constant within comparisons. Unsupported or backend-forced settings must be explicitly recorded rather than claimed to be controlled.

## 5. Prompting, decoding and independence

### Prompt configuration

Use a localized system prompt for every language, with equivalent instructions. Ask for a solution in the same language as the question, followed by an unambiguous machine-readable final answer. Proposed protocol for initial implementation:

| Language | System prompt (draft; operator to review) |
|---|---|
| ko | 문제를 충분히 검토하고 한국어로 풀이하세요. 마지막 줄에는 FINAL: 뒤에 최종 정답만 적으세요. |
| en | Solve the problem carefully and explain your solution in English. On the last line, write only your final answer after FINAL:. |
| ja | 問題を十分に検討し、日本語で解き方を説明してください。最後の行に FINAL: に続けて最終的な答えだけを書いてください。 |

Use a stable language-neutral final-answer protocol, for example `FINAL: 12` or `FINAL: B`. Include any answer-format instruction in all matched versions. Store exact message text and a prompt version/hash. The fixed marker is a formatting convention, not a language constraint on the solution.

Do not treat generated explanations or reasoning traces as a faithful account of internal computation.

### Independent requests

- Each inference gets only the localized system instruction and one current item (plus its answer-format requirements if needed).
- No previous answers, history, session/thread IDs, retrieval, tools, or few-shot solved examples.
- Use a stateless chat-completion request. Never reuse a stateful conversation.
- Ordinary prompt-prefix caching may be acceptable because it reuses equivalent computation, not prior answers. Keep caching configuration stable and record it if known.
- A separate model reload between questions is unnecessary.

### Decoding policy

- Use low but nonzero randomness and repeat each condition.
- Pilot candidates: temperature 0.3–0.5. Select and freeze a common value before the main run.
- Record reproducible per-trial seeds if the backend supports them. Use a deterministic seed schedule changing by repeat, paired across corresponding language versions where practical; record unsupported/ignored seeds. Equal seeds across different prompts do not guarantee equal random trajectories.
- Top-p, top-k and other supported sampler settings must be fixed and documented.
- Do not artificially constrain explanation length. Allow a generous shared output ceiling within the context budget, as a guard against runaway generation. Set exact value after pilot; log any truncation, context error or length stop. If frequent truncation occurs, revise the ceiling and restart the affected comparison under a new frozen configuration rather than cherry-picking retries.
- Inference answers should be in the prompted language as instructed. Log language mismatch/mixing separately from correctness. Where appropriate, mark short or uncertain language detections as unknown and support manual review. The FINAL marker and mathematical symbols do not count as foreign-language switches.

## 6. Execution and performance

### Pilot first; scale from measured throughput

No final item count or repeat count yet. Begin with a small balanced sample across all languages/categories. Measure prompt processing, time-to-first-token where supported, generation speed, memory and overall throughput. Compare safe concurrency options (e.g. 1, 2, 4) instead of assuming more parallel requests are faster. Estimate wall time:

```text
planned_trials = sum over selected models of (valid item-language pairs × repeats)
estimated_seconds ≈ planned_trials / measured_completed_trials_per_second
```

Estimate by model and workload where possible, not from a single unrelated prompt. Include model load time separately. Local inference avoids per-call API charges but still consumes time, electricity and memory.

After pilot:
1. Choose models, balanced dataset size, repeats, sampler settings and safe limits.
2. Freeze a manifest and analysis plan.
3. Run primary experiments; if an extension is needed, create a separately identifiable run rather than selectively changing a completed condition.

### Scheduling

- Group tasks by model to minimize model swaps/loading time.
- Within each model, shuffle trial order with a recorded scheduler seed, balancing condition order where practical.
- Use asynchronous HTTP I/O and a bounded queue. Apply configurable per-provider concurrency and request timeout.
- Stream outputs when supported; record wall-clock timing with monotonic clocks and any reliable backend metrics. Avoid counting load/preflight time as inference latency.
- Throughput is primarily limited by model inference, not Python; profile before rewriting components.
- If latency is measured under concurrency, label it as such. Use consistent concurrency and warm-up policy across primary timing measurements where feasible; do not confuse server queue time with generation time.
- Provide progress, ETA (rolling estimate with sample count), pause/resume, cancel and clean shutdown. Do not start a new trial while paused; allow existing requests to settle or record interruption.
- Persistent trial keys prevent duplicated final results on resume. Use a single writer or safe serialized transactions in SQLite.

### Failure taxonomy

| Condition | Action |
|---|---|
| Network/transient transport error | Bounded retries with backoff; log attempts |
| Model/server configuration error or OOM | Halt/pause and report; do not silently change settings |
| Timeout | Record separately; retry only under a predefined technical retry policy |
| Wrong answer | Score incorrect; never re-answer to obtain a correct answer |
| Missing/malformed FINAL marker | Record format failure; deterministic fallback or manual review, not a fresh generation |
| Truncation/runaway output | Record incomplete generation and finish reason; do not silently discard |
| Process interruption | Persist state, resume outstanding trials; interrupted attempts remain in audit log |

Logical trials and technical attempts must be distinct. Retry only documented technical failures without a valid completed response. Define maximum retries and timeout in the run manifest. Do not suppress model-originated failures. No repeated runs merely to improve accuracy.

## 7. Scoring

Use deterministic grading as the default:
- Multiple choice: parse a stable label (A/B/C/D etc.).
- Integer/decimal/fraction: safe parser, explicit tolerance only when item specifies it.
- Short answer: item-specific accepted normalized alternatives and language equivalences.
- Ambiguous or unresolved output: review queue with original response and grading rationale; no automatic LLM judge for primary scores.
- If a valid solution has an invalid FINAL marker, record formatting separately and permit a prespecified fallback or manual adjudication. Record scorer version and adjudication; hide model/language metadata where possible during human review.

Track separately:
1. Correctness (correct / incorrect / unresolved).
2. Generation and technical status.
3. Format compliance.
4. Requested-language compliance.

Define denominators before main-run analysis. For successful model requests, report answer success including model-originated incomplete/unparseable responses as failures in a strict measure; also report reviewed semantic accuracy where applicable. Genuine technical failures remain identifiable and outside the model-response denominator, with coverage and counts reported. Unresolved cases must never disappear silently; disclose sensitivity to counting them as failures.

Do not execute arbitrary model output or dataset expressions as code.

## 8. Data collection and persistence

Use SQLite as canonical storage, with append-only raw attempt records and CSV/JSONL exports. Write results incrementally and make runs resumable after a crash.

Suggested entities:
- `runs`: manifest, stage, dataset hash, scheduler seed, created timestamp, status.
- `models`: exact checkpoint and runtime metadata, documentation references, capability flags.
- `items`: versioned prompt/answer data and provenance.
- `trials`: run/model/item/language/repeat key, requested settings, state, grading.
- `attempts`: trial ID, attempt number, timestamps, raw completion, error, actual usage.
- `reviews`: adjudication, reason, reviewer identifier, scorer version.

Collect at minimum for every trial:
- IDs: run, item, related item group, model, language, original language, source, category, difficulty, repeat and seed.
- Exact system/user prompts and full raw provider response, including visible reasoning/solution and separate reasoning field if the provider returns one.
- Parsed answer, correctness, grading decision/reason and format/language compliance.
- Input/output tokens and total tokens where reported; distinguish hidden reasoning token counts if separately exposed. Record missing metrics as null, never zero.
- Request start/end, wall latency, time to first token, generation duration/tokens per second when measurable; finish reason and errors.
- Effective configuration, backend and environment references, retry history.

Export UTF-8 CSV and JSONL plus run manifest for independent analysis. Preserve multilingual strings without lossy normalization. Use SQLite WAL if appropriate; validate uniqueness and indexes for common analysis filters. Keep raw data immutable and allow score revisions without overwriting raw responses. Do not log API credentials.

## 9. Statistical analysis and visualization

Provide both descriptive and inferential analysis. Make the formulas, sample counts and assumptions understandable to the student.

### Primary endpoints

- Accuracy by model × input/required output language × category.
- Language gap: pairwise percentage-point differences and maximum minus minimum accuracy over the three core languages. Report actual accuracy and direction as well as the gap (a uniformly poor model can have a small gap).
- E2: change in language gaps across documented sizes within each model family. Do not pool unlike families into an unsupported causal claim.

### Secondary endpoints

- Accuracy by difficulty, original language, translated/original status, and benchmark/new source.
- Input/output tokens: mean, median, distribution, paired differences and ratios where meaningful. Show within-model comparisons; raw token counts across tokenizers are not equivalent units of text.
- Latency and throughput with measurement context.
- Repeat consistency (e.g. modal normalized-answer proportion and all-repeats agreement) and answer/format/language compliance.
- Examples of common failures, drawn transparently rather than cherry-picked.
- Associations between token counts, correctness, language switching and latency are exploratory, not proof of mechanism.

### Inference

- Use matched items, not independent language samples; repeated outputs from one item are not independent questions.
- Estimate per-item mean accuracy across repeats, then aggregate using a prespecified weighting scheme (default: equal item weight within each category; pooled category weighting documented).
- For confidence intervals and pairwise language gaps, implement paired bootstrap resampling at item level (or grouped item-family level for related variants), preserving all language/repeat observations. Stratify by category if required by the design; expose seed and resample count. Report 95% confidence intervals and effect sizes.
- For single-response matched binary data, McNemar's test is a possible secondary test; for repeated responses use a suitable paired item/group-level permutation or bootstrap method rather than treating every generation as independent. If reporting multiple confirmatory pairwise p-values, use a prespecified correction such as Holm. Label all extra unplanned comparisons exploratory.
- Handle incomplete matched item sets explicitly and report missingness per condition; no silent denominator changes.
- Where sample size or design is insufficient for inference, provide descriptive results and state the limitation. Avoid interpreting non-significance as proof of equality.
- Pilot, main, and exploratory runs must remain distinguishable in the analysis.

### Charts

1. Grouped bar chart with accuracy and confidence intervals by model/language.
2. Heatmap of category × language accuracy (filter by model).
3. Model size vs language gap line/dot chart, separate series per family.
4. Token count and latency distributions with paired comparisons.
5. Origin-language × presented-language matrix and format/language compliance breakdown.
6. Raw counts, missing/failure counts and sample sizes alongside charts.

Use real results only; mock charts must be labeled synthetic. Export charts (HTML and optionally PNG/SVG), result tables and machine-readable summary metadata. No invented results or automatic claims about causes.

## 10. Software architecture

Python, modular and typed. Suggested stack (validate compatibility before pinning):
- Core: `asyncio`, `httpx`, `pydantic`, SQLite standard library.
- CLI: argparse or Typer.
- Analysis: pandas, NumPy, SciPy.
- UI: FastAPI and Plotly with a lightweight browser frontend; choose simple HTML/JS initially instead of unnecessary frontend build infrastructure.
- Tests: pytest; reproducible dependency lock and lint/format configuration.

Suggested layout:

```text
prism-bench/
  pyproject.toml
  README.md
  SPEC.md
  src/prism/
    cli.py
    config.py
    dataset.py
    providers/
      base.py
      openai_compatible.py
    runner/
      scheduler.py
      executor.py
    scoring/
      parser.py
      graders.py
    storage.py
    analysis/
      statistics.py
      charts.py
    web/
      app.py
      static/
  datasets/
    sample/
  configs/
    pilot.example.yaml
  tests/
  artifacts/            # ignored; DB, local exports, logs
```

Provider abstractions must allow capability discovery and optional metadata, but initial implementation need only implement the OpenAI-compatible endpoint pattern (typically model listing and chat completions). LM Studio-specific model load/unload can be an optional feature after capability verification. Do not require a paid OpenAI key. An endpoint may be selected explicitly by the operator; default to local-only access. Avoid sending data to remote or paid endpoints by default.

Suggested CLI contracts (proposed, adapt consistently):
```bash
prism validate --dataset datasets/sample/items.jsonl
prism pilot --config configs/pilot.yaml
prism plan --config configs/main.yaml
prism run --config configs/main.yaml
prism status --run RUN_ID
prism resume --run RUN_ID
prism analyze --run RUN_ID --out artifacts/analysis
prism export --run RUN_ID --format csv
prism serve --host 127.0.0.1 --port 8080
```

Exact syntax may change; document the implemented interface. Plan/dry-run must validate and display counts and settings without sending inference requests.

### Dashboard

The UI should make experiments operable from another authorized device on the private network when configured, useful for a headless Mac mini.
- Configure model/endpoint, languages, dataset/category filters, repeat count, sampler, concurrency and output guard.
- Preview trial count and estimated duration based on pilot.
- Start/pause/resume/cancel with confirmation for destructive actions.
- Show progress, completion rate, active model, recent errors and ETA.
- Browse trial details, manual review queue, run history, filters and charts.
- Export results and manifests.

Default bind to loopback; use authorized SSH port forwarding or an operator-approved authenticated private network setup for remote dashboard access. Do not expose an unauthenticated inference endpoint or control dashboard publicly. Separate the UI from the experiment engine so closing the browser does not stop the run.

## 11. Acceptance tests

Before calling v0.2 research-ready:

- Validate dataset schema, IDs, matched language coverage, answer validity, and review status.
- In a mock 2-item × 3-language × 2-repeat × 1-model run, create exactly 12 logical trials; preserve independent request payloads.
- Verify that localized messages contain no previous trials or answers.
- Verify expected success, wrong answer, malformed marker, numeric/fraction parsing, language mismatch, truncation, unavailable usage metrics and transport failure handling with mocks.
- Prove technical retries do not create extra logical trials; confirm wrong answers are never retried.
- Interrupt and resume a run with no duplicate completed logical results.
- Verify shuffled schedules reproduce from a recorded seed; all expected trial keys are present.
- Use a tiny known synthetic dataset to test score denominators, paired difference, bootstrap, missing data and statistical output. Label synthetic output clearly.
- Confirm exports round-trip Korean/Japanese strings; run manifests can reconstruct planned conditions.
- Execute a small real local-model pilot after approval; inspect loaded model/environment, latency, memory, output length, response fields and inference independence. Record actual capabilities and limitations.
- Verify dashboard operations and charts against the same SQLite run; UI remains responsive during inference.

## 12. Research report mapping (student-facing)

Keep a research log, not a fabricated completed report. Record what was actually done, including failures and revisions.

| 보고서 항목 | Prism 활용 방안 |
|---|---|
| 1. 당연한 답에 던진 질문 | 같은 의미라면 질문 언어와 관계없이 AI 성능이 같을지 의문 제기 |
| 2. 탐구 질문과 예상 | 언어 및 유형 효과 가설, 규모에 따른 격차 변화 예상 |
| 3. 교과 개념 | 토큰화, 확률 분포/샘플링, 통제 변인, 표본·정답률·신뢰구간 |
| 4. 책 속의 책 | 실제 읽은 도서와 논문/자료의 주장 비교 및 반론 |
| 5. 첫 번째 탐구 | E1: 언어 × 추론 유형 비교, 실제 표와 사례 |
| 6. 탐구 속의 탐구 | E1의 결과를 보고 새 질문을 명시한 뒤 E2: 동일 계열 내 규모 변경 |
| 7. 어려움과 극복 | 실제 번역 검증, 문항 난이도 조정, 기술 오류와 해결 기록 |
| 8. 결론과 한계 | 실제 결과로 답변; 모델 선택, 번역 편향, 오염 가능성, 양자화, 제한된 컴퓨팅 환경 |
| 9. 생각의 변화 | 사전 가설과 실제 결과 비교, 후속 연구 제안 |
| 10. 참고 자료와 AI 기록 | 읽은 범위, 출처/날짜, 생성·번역·코딩 도움, 수용·수정·거부한 이유 |

The report must not imply that local-model results generalize to current frontier systems, all LLMs, or all languages. If the main study requires both localized input and output, describe the observed difference as a whole language-condition effect rather than isolated input-only causation. Do not infer training corpus proportions or internal reasoning language just from performance or generated text.

For the required reading section, identify legitimate books/papers separately, inspect them, record the specific pages/sections actually read and cite them. No books or papers have been selected/confirmed by this specification.

## 13. Decisions still pending

The following are intentionally not finalized:
- Exact related school subject/unit and reference books/papers.
- Model checkpoints, sizes, language specialization evidence, licenses and quantization scheme.
- Existing benchmark sources/licenses, original-item counts, translations and review criteria, difficulty thresholds.
- Main-run dataset size, repeats and duration/deadline.
- Exact temperature (pilot candidate range 0.3–0.5), supported sampler options, output ceiling, timeouts, concurrency and seeds.
- Final statistical weighting/analysis plan and manual grading rules after inspecting the dataset, before the main run.
- Additional languages; repository name availability and public-release licensing.

## 14. First assignment

1. Inspect the repository/environment.
2. Propose a minimal implementation plan for milestone A consistent with the specification.
3. Implement local-only CLI, validation, mock provider, OpenAI-compatible adapter, SQLite storage, deterministic grading and export.
4. Add tests and a small clearly marked synthetic dataset; do not treat it as the study dataset.
5. Report how to launch a dry-run and a local pilot, what was tested, remaining limitations and decisions requiring approval.

Stop at the milestone A gate for review. Then proceed to research-ready UI and analytics with the operator's direction. Do not start B/C or conduct a full benchmark independently.
