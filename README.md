# Prism

Prism은 한국어·영어·일본어로 같은 추론 문제를 풀게 하여 로컬 LLM의 다국어 추론 성능을 비교하기 위한, 로컬 우선(local-first) 벤치마크 도구입니다. 고등학생 연구 프로젝트용으로 만들었으며, 모든 데이터는 내 컴퓨터의 SQLite 파일에만 저장됩니다.

## 현재 범위 (Milestone A)

구현된 것: 데이터셋 검증, 실행 계획(`plan`), mock 및 OpenAI 호환(LM Studio) 제공자, SQLite 저장, 결정적 채점, 일시정지/재개/취소, 검토(review) 대기열, CSV/JSONL 내보내기.

아직 없는 것: 통계 분석, 부트스트랩, 차트, 대시보드, 모델 로드/언로드. 이 도구는 **점수를 세어 보여 줄 뿐** 통계적 결론을 내리지 않습니다.

**주의:** `datasets/sample`의 데이터는 소프트웨어 시험용 **합성(SYNTHETIC) 데이터**이고, 프롬프트(`configs/prompts/v0.1-draft.yaml`)는 **초안(draft)** 입니다. 이 데이터로 얻은 숫자는 연구 결과가 아닙니다. 합성 데이터로 만든 실행은 출력과 내보내기 파일마다 `SYNTHETIC`/`synthetic=true`로 표시됩니다.

## 설치

Python 3.15 가상환경을 사용합니다.

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.lock   # 검증된 버전 그대로
.venv/bin/pip install --no-deps -e .
```

이하 명령은 `.venv/bin/prism ...` 또는 `.venv/bin/python -m prism ...` 로 실행합니다. 모든 명령에 `--db <경로>`(기본값 `artifacts/prism.db`)를 줄 수 있습니다.

## mock 실행 따라 하기 (네트워크·모델 불필요)

```bash
prism validate --dataset datasets/sample/manifest.json   # 데이터셋 검증 (문제가 있으면 종료 코드 1)
prism plan --config configs/mock.example.yaml            # dry-run: 네트워크도 DB도 쓰지 않음
prism run  --config configs/mock.example.yaml            # 실행 ID를 바로 출력하고 진행률은 stderr에 표시
prism status                                             # 실행 목록
prism status --run <RUN_ID>                              # 한 실행의 상세 상태
prism export --run <RUN_ID> --format all                 # artifacts/exports/<RUN_ID>/ 에 저장
```

mock 제공자는 가짜 응답을 돌려줄 뿐이며, 실제 모델 속도나 성능에 대해 아무것도 알려 주지 않습니다.

## dry-run (`plan`)

`prism plan --config <설정>` 은 단계(stage), 합성 여부, 데이터셋/프롬프트 버전과 짧은 해시, 모델, 언어, 범주별 문항 수, 반복 수, 계획된 시행(trial) 수, 샘플링 설정, **전송되지 않는 샘플링 항목(백엔드 기본값)**, 실행 정책, 프롬프트 상태(draft 여부)를 보여 줍니다. 네트워크 연결도 DB 생성도 하지 않습니다.

`--from-run <RUN_ID>` 를 주면, 그 실행에서 **완료된 시행**만으로 모델별 초당 시행 시간과 전체 예상 시간을 계산합니다. 시도(attempt)의 시작·종료 시각이 덮는 실제 경과 시간(겹치는 구간은 한 번만 계산)을 쓰므로 동시 실행도 반영되며, 표본 수를 함께 표시합니다. 모델 로드 시간은 **포함되지 않습니다.** 데이터가 없는 모델은 추정하지 않고 그렇다고 알려 줍니다.

## 파일럿 (실제 로컬 모델)

1. **먼저 연구 책임자(운영자)의 승인**을 받습니다. 설정(`configs/pilot.example.yaml`)의 값은 예시이며 파일럿 후에 확정합니다.
2. 운영자가 직접 LM Studio를 실행하고 로컬 서버를 켜고, 사용할 모델을 **직접 로드**합니다. Prism은 모델을 로드하거나 언로드하지 않으며, 로드된 모델이 없으면 실행을 중단합니다.
3. `prism plan --config configs/pilot.example.yaml` 로 계획을 확인합니다.
4. `prism pilot --config configs/pilot.example.yaml` 을 실행합니다. (`stage: pilot` 설정만 받으며, `prism run`은 파일럿 설정을 거부하고 `pilot`을 안내합니다.)
5. 끝나면 `status`, `review list`, `export` 로 확인하고, 응답 필드·환경 정보·지연 시간·출력 길이를 점검하여 설정을 확정합니다.

## 일시정지 / 재개 / 취소

```bash
prism pause  --run <RUN_ID>    # 새 시행 시작을 멈추고, 진행 중인 요청이 끝나길 기다림
prism resume --run <RUN_ID>    # 데이터베이스에 저장된 내용만으로 재개 (설정 파일을 다시 읽지 않음)
prism cancel --run <RUN_ID> --yes   # 영구 취소
```

- 실행 중 Ctrl-C(SIGINT)를 한 번 누르면 깨끗하게 멈추고(종료 코드 3), 두 번 누르면 진행 중인 요청을 `interrupted`로 기록하고 중단합니다.
- 프로세스가 강제 종료(kill -9)되면 상태는 `running`으로 남지만 `status`가 "프로세스가 죽었음"을 알려 주고 `resume`으로 이어 갑니다. 끝나지 않은 시도는 `interrupted`로 기록되며 완료된 시행은 다시 요청되지 않습니다.
- `resume --requeue-failures` 는 `technical_failure`/`timeout` 시행만 다시 대기 상태로 돌립니다. 환경(모델 지문)이 바뀌어 중단된 경우 `--accept-changed-environment` 로 명시적으로 허용할 수 있습니다.
- 종료 코드: `0` 완료, `1` 검증/사용 오류, `2` 중단(halted), `3` 일시정지·인터럽트, `4` 취소.

## 검토 (review)

자동 채점이 `unresolved`이거나 검토 표시(needs_review)가 붙은 시행은 사람이 판정합니다.

```bash
prism review list --run <RUN_ID>
prism review set --trial <ID> --decision correct|incorrect|unresolved --reviewer <이름> --reason "<이유>"
```

`review list`는 **블라인드**입니다. 모델 이름과 요청된 언어를 숨기고, 시행 번호·문제 텍스트·기대 답·응답·채점 이유만 보여 줍니다(언어는 글 자체로만 추정할 수 있음). 검토는 자동 채점을 고치지 않고 **추가로 기록**됩니다. 채점기 버전이 바뀌어 새 채점(`prism rescore`)이 생기면, 이전 채점에 대한 검토는 `stale`(낡음)로 표시되고 자동으로 이어받지 않습니다.

`prism rescore --run <RUN_ID>` 는 현재 채점기 버전과 다른 버전으로 채점된 완료 시행에 **새 채점을 덧붙입니다**(`--force`는 전부). 옛 채점은 지워지지 않으며, 실행 중에는 거부됩니다.

## 내보내기

`prism export --run <RUN_ID> [--format csv|jsonl|all] [--out DIR] [--bom] [--force]`

| 파일 | 내용 |
|---|---|
| `trials.csv` / `trials.jsonl` | 논리적 시행 1개당 1행(대기·실패 포함) |
| `attempts.jsonl` | 모든 시도(원본 응답 전문 포함) |
| `events.jsonl` | 실행 이벤트(시작, 재개, 경고, 재채점 등) |
| `items.jsonl` | 실행 당시의 문항 원본(출처, 라이선스, 번역 이력, 검토 상태) |
| `manifest.json` | 저장된 매니페스트 원본 + 그 SHA-256, 실행 ID/상태, 환경 기록 |

- UTF-8, 유니코드 정규화 없음. 값이 없으면 CSV에서는 빈 칸, JSON에서는 `null`이며 0으로 채우지 않습니다. Excel에서 열려면 `--bom`.
- 자동 채점(`auto_correctness`), 검토 판정(`review_decision`, `review_state`), 최종 판정(`final_correctness`)은 별도 열입니다. 최종 판정은 **현재 채점에 대한 검토**가 있으면 그것, 없으면 자동 채점입니다.
- 모든 행에 `stage`와 `synthetic`이 들어 있습니다. 기존 파일은 `--force` 없이는 덮어쓰지 않으며, 임시 파일에 쓴 뒤 이름을 바꿔 저장합니다.
- JSONL은 `\n`으로만 줄을 나눕니다(U+2028/2029는 이스케이프됨).

## 상태와 점수의 의미

시행(trial) 상태

| 상태 | 뜻 |
|---|---|
| `pending` | 아직 끝나지 않음 |
| `completed` | 모델이 끝난 응답을 냄. 오답·형식 오류·잘림도 여기에 속함 |
| `technical_failure` | 네트워크 등 재시도를 모두 소진 |
| `timeout` | 시간 초과(기본은 재시도 안 함) |
| `context_error` | 서버가 컨텍스트 크기 문제로 거부 |

채점은 정답 여부, 생성 상태, 응답 형식, 요청 언어 준수 여부를 따로 기록합니다.
정답 상태는 `correct`/`incorrect`/`unresolved`이며 생성 상태는
`complete`/`truncated`/`empty`/`other`입니다. 요청 언어 준수 상태는
`compliant`/`mismatch`/`mixed`/`unknown`입니다.
채점기 버전 2는 값이 비어 있는 `FINAL:` 표지 뒤의 첫 번째 비어 있지 않은 줄을
`next_line`으로 기록합니다. 표지가 없는 완료 응답은 화면에 표시되는 답변의 마지막
`\boxed{…}`를 `boxed_fallback`으로 처리합니다. 여러 상자가 하나의 답을 이루거나
값이 모호하면 검토 대상으로 남깁니다. 엄격한 형식 준수는 `ok`로 표시합니다.

분모(denominator)

- **엄격 정확도**: 분모는 `completed` 시행 수이며 `unresolved`(와 아직 채점 안 된 것)는 실패로 셉니다. 예: `strict accuracy: 40 correct of 60 completed trials`.
- **해결된 것만**: `correct / (correct + incorrect)` 의 개수도 함께 보여 줍니다.
- **엄격한 형식**: 완료 시행 중 형식이 `ok`이고 정답인 시행을 집계합니다.
  `prism analyze`의 정확도 표에도 `strict_format` 민감도 행이 표시됩니다.
- `technical_failure`, `timeout`, `context_error`, `pending` 은 모델 응답이 아니므로 분모 밖입니다. 대신 **커버리지**(`N of M planned trials produced a model response`)로 보고합니다.
- 비율(%)이나 신뢰구간은 계산하지 않습니다. 개수와 분모만 표시합니다.

## 무결성 보장

- 시도·결과·채점·검토는 추가만 되는(append-only) 기록이며 DB 트리거가 수정·삭제를 막습니다. 매니페스트와 시행 정의도 변경할 수 없습니다.
- 끝난 응답은 오답, 형식 오류, 잘림이어도 **다시 요청하지 않습니다.** 재시도는 `TransientError`(그리고 설정 시 타임아웃)에만 있고 횟수가 제한됩니다.
- 각 요청은 `[system, user]` 두 메시지만 담으며 실행을 만들 때 한 번 만들어 저장한 그대로 전송됩니다. 이전 시행이나 정답은 들어가지 않습니다.
- 시드는 항목·반복에서 정해지며(언어·모델과 무관) 같은 문제의 세 언어 버전이 짝지어집니다. 순서는 기록된 스케줄러 시드로 재현할 수 있습니다.
- 원문 응답은 그대로 저장하고, 정규화는 파싱용 사본에만 합니다. 모델 출력을 코드로 실행하지 않으며 자동 LLM 채점도 없습니다. 자격 증명은 DB·로그·매니페스트에 쓰지 않습니다.
- 실행기는 DB 옆 잠금 파일로 한 번에 하나만 실행됩니다.

## 한계

- **시드 지원은 검증되지 않았습니다.** 시드를 요청에 넣지만 백엔드가 지키는지는 확인하지 않았습니다.
- LM Studio의 **오류 응답 형태는 문서화되어 있지 않아** HTTP/오류 분류는 파일럿 전까지 검증되지 않았습니다.
- **언어 판별은 휴리스틱**(문자 종류 비율)입니다. 짧은 응답이나 한자만 있는 응답은 `unknown`이 될 수 있습니다.
- 예시 데이터는 합성이고 프롬프트는 초안입니다. `main` 단계는 합성 데이터를 거부합니다.

## 개발

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy
```

설계 계약은 `docs/design-a.md`, 요구 사항 원문은 `SPEC.md` 입니다.

## 분석 보고서

```sh
prism analyze --run RUN_ID --out artifacts/analysis/RUN_ID
prism analyze --run RUN_A --run RUN_B --out artifacts/analysis/combined
```

다른 데이터베이스는 `--db PATH`로 지정합니다. 기존 분석 파일을 덮어쓰려면 `--force`를
사용합니다. `report.html`은 브라우저에서 바로 열 수 있으며, 같은 폴더에 CSV 표,
`summary.json`, 발표용 PNG(16:9, 200 dpi)와 SVG가 저장됩니다.
여러 실행을 합칠 때는 데이터셋, 프롬프트, 샘플링, 언어, 반복 수, 채점기 버전과 실험 단계 및
합성 여부가 같아야 하며 각 모델은 한 실행에만 있어야 합니다.
미완료 실행에는 `INCOMPLETE`가 표시됩니다. 시간 초과를 포함한 분모 차이와 공통 비교에서
빠진 문항은 보고서에서 확인할 수 있습니다.
