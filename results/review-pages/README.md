# 검토 화면

탐구 중에 검토자(학생 연구자 1명)가 실제로 쓴 화면이다. 브라우저로 열면 내용은 그대로 보이지만, 저장 기능은
Claude 아티팩트 안에서만 동작하므로 여기서는 "저장할 수 없습니다"가 뜬다.

| 파일 | 언제 | 무엇을 |
|---|---|---|
| `item-review-1.html` | 12월 21일 오전 | 처음 만든 50문항: 세 언어가 같은 뜻인지, 답이 하나뿐인지 |
| `item-review-2.html` | 12월 21일 오후 | 보정 뒤 고친 문항과 새로 만든 어려운 문항 |
| `answer-check.html` | 12월 22일 아침 | 자동 채점이 판단하지 못한 주 실험 답변 40개(카드 27장). 모델 이름은 가렸다 |

- 문항과 확인할 점은 AI가 썼다. 화면에 주황색으로 표시한 곳은 AI(GPT-6.2 Sol)의 사전 점검이 짚은 부분이다.
- 결정 기록: `item-review-decisions.jsonl`(문항별 결정과 메모), `answer-check-decisions.json`(카드별 결정).
- 답변 확인 결과는 `prism review`로 DB에 기록했고, `../responses/main-gemma-4.jsonl.gz`의 `human_review`에 들어 있다.
