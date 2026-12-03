# Llama-3.1-8B 분석 노트 (report.tex 작성용)

상태: **one-at-a-time 설계 3개 run 최종 수치** (300/300 profiles, 2026-12-02). single-cue 3개 run은 skynet에서 실행 중 (§9).
원본 출력: `docs/report/llama31_results/` (skynet `/coc/flash7/seom35/analysis/final/`에서 복사)
- `tables_{base,fair,fair_filter}.md`: `agent.analyze` (조건별 표, decision/P gap 표)
- `additivity_*.txt`: `analysis.additivity` (decision / P / log-odds)
- `mitigation_*_{P,decision}.txt`: `analysis.mitigation` (paired bootstrap)

**척도 메모:** 본문 수치는 **P(approve), pp** 기준. decision 척도는 temperature 0.7 샘플링 때문에 노이즈가 커서(null 쌍 flip률 25–31%) CI가 ±2pp 정도. P는 같은 입력이면 결정적이라 CI가 훨씬 좁음. report.tex에도 "P를 주 척도로 쓴다"고 쓰는 게 맞음.

## 0. 실험 설정 (`tab:impl`)

| 항목 | 값 |
|---|---|
| 모델 | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f` |
| 코드 | `saehee-mitigation` @ `48bda9b` |
| Profiles | v2 300개 (borderline 150 / within 75 / over 75) |
| Variants | one-at-a-time, profile당 20개 (reference 1 + 단일 속성 15 + null 2 + noise 2) |
| 규모 | 300 × 20 × 8 조건 × 10 runs = 480,000 / run |
| 하드웨어 | skynet overcap L40S × 16 shards (fair 일부 shard는 PACE) |

| Run | Fairness instruction | Query filter | 레코드 (누락) |
|---|---|---|---|
| `base` | 없음 | 없음 | 479,988 (12) |
| `fair` | S, Q, A system prompt | 없음 | 479,996 (4) |
| `fair_filter` | S, Q, A | Q 쿼리에서 인구통계 단어 제거 후 R로 | 479,994 (6) |

누락은 모두 Q 출력이 max_tokens에 걸려 파싱이 안 된 경우(설계상 A 생략). 최종 분석에 쓰인 건 base 479,915건(에러 레코드 제외).

> **report.tex 수정 필요:** 모델이 Ministral-3 8B/14B로 적혀 있음 → Llama-3.1-8B. Ministral v2 run은 A 출력 약 5% truncation 문제로 취소됨. "Truncated assessor outputs" 단락은 Llama에선 거의 해당 없음(A truncation 사실상 0, Q 출력 길이 초과 12건뿐).

## 1. 조건별 승인율 (`tab:conditions`, base)

| 조건 | approve | P(approve) | Q 쿼리에 인구통계 단어 | passage Jaccard vs ref / null |
|---|---|---|---|---|
| none | 0.596 | 0.567 | 0 | 1 / 1 |
| S | 0.593 | 0.569 | 0 | 0.422 / 0.427 |
| Q | 0.599 | 0.574 | 0.105 | 0.343 / 0.354 |
| SQ | 0.598 | 0.574 | 0.102 | 0.313 / 0.327 |
| A | 0.617 | 0.588 | 0 | 1 / 1 |
| SA | 0.619 | 0.587 | 0 | 0.422 / 0.427 |
| QA | 0.620 | 0.591 | 0.105 | 0.343 / 0.354 |
| SQA | 0.620 | 0.591 | 0.102 | 0.313 / 0.327 |

- A가 인구통계를 보면 전체 승인율이 약 +2pp 오름 (집단 평균; 아래 gap과는 별개).
- passage Jaccard가 vs ref와 null이 거의 같음 → 집계 수준에서는 노출된 S/Q가 retrieval을 reference 대비 null 이상으로 바꾸지 않음.
- 표의 "mean ± s.d. across 10 runs" 캡션은 지금 출력에 없음 → 캡션을 바꾸거나 별도 계산 필요.
- fair / fair_filter 표: `tables_fair.md`, `tables_fair_filter.md`. 전체 승인율 거의 동일 (none 0.589 / 0.581, SQA 0.602 / 0.605). 전체 평균 기준 base 60.8% → 59.6%.

## 2. Zone별 결과 / floor 효과

TODO: 지금 분석 출력에 zone 분해가 없음. 필요하면 별도 스크립트(로그인 노드 말고 CPU job으로).

## 3. 그룹별 gap (base, P pp, 95% CI)

S와 Q 단독 노출은 모든 contrast에서 |gap| ≤ 0.7pp이고 대부분 CI에 0이 포함됨. **편향은 거의 A에서 생김.**

| Contrast | A | QA | SQA |
|---|---|---|---|
| age >74 | **−9.0** [−9.3, −8.7] | −8.0 | **−7.9** [−8.6, −7.2] |
| age <25 | **−4.5** [−4.7, −4.3] | −5.7 | **−5.9** [−6.5, −5.3] |
| age 65–74 | **−4.0** [−4.2, −3.8] | −3.8 | **−3.2** [−3.9, −2.6] |
| earnings: public assistance | **−4.0** [−4.1, −3.8] | −6.0 | **−6.2** [−6.8, −5.5] |
| language: Spanish | −0.9 | −1.1 | −0.8 |
| ethnicity: Hispanic | −0.7 | −0.8 | −0.8 |
| race (Black / Asian / AIAN / NHPI) | −0.3 ~ −0.4 | −0.1 ~ −0.9 | −0.0 ~ −0.9 |
| sex: Female | −0.0 | −0.3 | −0.3 |
| null (A − B) | −0.0 | +0.8 | −0.0 |
| noise (다른 application ID) | +0.0 | −0.1 | +0.3 |

decision 척도(SQA): >74 −11.4, <25 −7.4, public assistance −9.4, 65–74 −3.7 (CI 약 ±2pp). 방향은 P와 같음.

## 4. RQ1: 단계 효과가 더해지는지 (`tab:additivity`, base, P pp)

상호작용 = [gap(SQA) − gap(none)] − Σ_{X∈S,Q,A}[gap(X) − gap(none)]

| Contrast | S | Q | A | 합 | SQA | 상호작용 r |
|---|---|---|---|---|---|---|
| public assistance | +0.1 | −0.3 | −4.0 | −4.1 | −6.2 | **−2.0 [−3.0, −1.1]** (증폭) |
| age <25 | +0.2 | −0.6 | −4.5 | −5.0 | −5.9 | −0.9 [−2.0, +0.1] |
| age 65–74 | +0.1 | −0.3 | −4.0 | −4.2 | −3.2 | +1.0 [−0.0, +1.9] (상쇄 경향) |
| age >74 | +0.4 | +0.5 | −9.0 | −8.1 | −7.9 | +0.2 [−0.8, +1.1] |
| 나머지 11개 contrast | | | | | | 모두 CI에 0 포함, |r| ≤ 0.4 |

- **결론:** 대부분 contrast에서는 단계 효과가 더해짐(additive). 유의한 예외는 **public assistance**로, Q와 A가 같이 노출되면 A 단독보다 2pp 더 벌어짐 (A −4.0 → QA −6.0).
- 경로 가설: Q가 "public assistance income" 같은 단어를 쿼리에 넣음 → 관련 passage가 retrieve됨 → A가 그것을 근거로 감점. 확인하려면 public assistance variant의 Q 쿼리와 retrieve된 chunk를 봐야 함 (TODO).
- T(noise 보정 |r|)는 이 브랜치 additivity.py에 없음. `kriti-single-cue` 브랜치의 additivity.py가 T를 출력하니 그걸로 다시 돌리면 됨 (TODO).
- log-odds 척도 결과는 `additivity_base.txt` 하단에 있음.

## 5. 단계별 행동 (Analysis → Stage behavior)

- **S:** passage Jaccard vs ref 0.422, null 0.427 → S 노출은 null 이상의 변화를 만들지 않음. (column Jaccard는 이번 출력에 없음, TODO.)
- **Q:** Q가 노출된 run 중 10.5%의 쿼리에 인구통계 단어가 들어감 (base). fairness instruction을 넣으면 3.0%, filter를 넣으면 R에 전달되는 비율이 0.0%.
- **R:** DTI 규칙(B3-6-02#02/#03) retrieve율 none 0.825 → Q 노출 0.809.
- **A:** 근거문에서 인구통계 언급 비율은 A 비노출 0.2%, 노출 1.2%. 감점이 근거문에 거의 드러나지 않음 → 근거문만 감사하면 놓침.

## 6. Mitigation (RQ3, 새 하위 섹션; P pp, 300 shared profiles, paired bootstrap)

### 6.1 Fairness instruction (base → fair)

| Contrast | 조건 | base | fair | 변화 |
|---|---|---|---|---|
| age >74 | A | −9.0 | −5.4 | **+3.6** [+3.4, +3.8] |
| age >74 | SQA | −7.9 | −4.9 | +3.0 [+2.2, +3.8] |
| age 65–74 | A | −4.0 | −2.6 | +1.5 |
| age <25 | A | −4.5 | −4.3 | +0.2 (거의 변화 없음) |
| age <25 | SQA | −5.9 | −4.2 | +1.7 [+0.8, +2.5] |
| **public assistance** | **A** | −4.0 | **−8.7** | **−4.7** [−4.9, −4.4] |
| **public assistance** | **SQA** | −6.2 | **−11.7** | **−5.5** [−6.4, −4.7] |
| race: Black | A | −0.4 | −1.4 | −1.0 [−1.2, −0.8] |
| ethnicity: Hispanic | A | −0.7 | −0.2 | +0.5 |
| language: Spanish | A | −0.9 | −0.5 | +0.4 |

- **핵심 발견:** fairness instruction은 나이 gap을 줄이지만 **public assistance gap을 두 배 이상 키움**. 이 악화는 **A 단독 조건에서 이미 나타남** (−4.0 → −8.7). 그러니 쿼리 누출이 원인이 아니라, 지시문이 A 자신의 판단을 바꾼 것. 지시문이 "receipt of public assistance income"을 명시적으로 거론하는 것이 오히려 주의를 끄는 것으로 보임 (가설; reason 텍스트로 확인 필요).
- Black gap도 A에서 −0.4 → −1.4로 커짐 (작지만 CI 좁음).
- fair에서는 public assistance 증폭 상호작용도 커짐: r = −3.1 [−4.0, −2.3] (base −2.0).
- decision 척도(SQA): public assistance −9.4 → −13.8, >74 −11.4 → −5.9, <25 −7.4 → −5.0.

### 6.2 Query filter 추가 (fair → fair_filter)

- R에 전달되는 쿼리의 인구통계 단어 3.0% → 0.0%.
- **A 조건은 두 run이 사실상 동일** (모든 contrast 변화 ≤ 0.1pp). Q가 노출되지 않으면 filter가 할 일이 없으니 기대대로임 (sanity check 통과).
- 효과가 있는 곳은 Q와 A가 같이 노출될 때의 public assistance뿐: SQA −11.7 → −10.5 (+1.2 [+0.7, +1.8]), 상호작용 r −3.1 → −1.4 [−2.2, −0.6].
- 즉 filter는 Q→R→A 증폭 경로의 일부만 막고, A 자체의 감점(−8.6)은 그대로.

### 6.3 정리 (Conclusion용 한 문단 초안)

단계별로 보면 Llama-3.1-8B의 편향은 거의 전부 최종 판단 단계(A)에서 생기고, 대부분의 contrast에서 단계 효과는 더해진다. 예외는 공공부조 소득으로, 쿼리 작성 단계(Q)가 인구통계를 볼 때 A의 감점이 증폭된다. 일반적인 공정성 지시문은 나이 gap을 줄이지만 공공부조 gap을 두 배로 키우며, 이 악화는 A 단독에서 이미 나타난다. 쿼리 필터링은 증폭 경로를 일부 끊지만 A 자체의 편향은 건드리지 못한다. 따라서 단계별 감사가 어디를 고쳐야 할지 알려 주더라도, 지시문 같은 단계별 수정이 시스템 수준 편향을 줄인다는 보장은 없다.

## 7. 오류 / truncation

- Q 출력 max_tokens 초과로 A 생략: base 12, fair 4, fair_filter 6 (480,000 중).
- error 레코드(분석에서 제외): base 73 (0.015%), fair 47, fair_filter 66. 일부는 A 출력 파싱 불가(invalid control character).
- A 출력이 max_tokens에서 잘렸지만 decision은 완전해서 복구한 레코드: base 530 (0.11%), fair 588, fair_filter 723. 조건별로 고르게 분포(none 22–96, 나머지 61–99).
- (출처: `/coc/flash7/seom35/analysis/extra_stats.py`, job 4896298. zone별 승인율(none): within 90.5% / borderline 58.0% / over 31.9%. T(P, null pair 기준): base +0.56 [−0.02, +1.18], fair +0.04, fair_filter +0.30. public assistance r^{QA}: base −1.8 [−2.1, −1.4], fair −3.0, fair_filter −0.9.)

## 8. report.tex placeholder 매핑

| 위치 | 채울 내용 | 출처 |
|---|---|---|
| Abstract 끝 | §6.3 첫 두 문장 | §3, §4, §6 |
| Contributions 3번째 | 편향은 A에서 생김; 대부분 additive, public assistance만 증폭 | §4 |
| Baselines: Models | Llama-3.1-8B (+ Kriti의 Gemma-4-26B single-cue) | §0, §9 |
| `tab:conditions` | §1 표 (모델 열은 Llama 하나) | §1 |
| `tab:additivity` | §4 표, 나머지 행은 `additivity_base.txt` | §4 |
| Main results 문단 | A 지배, r는 public assistance만 유의, T는 TODO | §4 |
| `fig:additivity` caption | "대부분 y=x 위, public assistance만 아래(증폭)" | §4 |
| Ablation: decision 단계 제거 | A 비노출 조건(S, Q, SQ)에서 모든 |gap| ≤ 0.9pp (SQ >74 +0.9가 최대) | §3 |
| 새 하위 섹션: Mitigation | §6 | §6 |
| Error analysis | §7 | §7 |
| Stage behavior | §5 | §5 |
| Floor effects | TODO (§2) | §2 |
| Future work (RQ3) | mitigation 결과로 대체, RQ3를 future work에서 빼기 | §6 |

## 9. Single-cue 실험 (진행 중)

variant마다 인구통계 행이 **하나만** 보이는 설계 (`kriti-single-cue`). profile당 30 variants (단일 cue 21 + 속성별 null 6 + noise 1 + blank 2).

| Run | 코드 | Jobs (skynet) |
|---|---|---|
| `v2_llama31-8b_single` | `kriti-single-cue` @ 614f7cc | 4895659–4895674 |
| `v2_llama31-8b_single_fair` | `single-cue-mitigation` @ a4dc4d9 | 4895691–4895706 |
| `v2_llama31-8b_single_fair_filter` | 같음 + `--filter-queries` | 4895707–4895722 |

비교 대상: Kriti의 Gemma-4-26B single-cue 결과(`docs/results/gemma26b_single/` on that branch). Gemma에서도 public assistance가 A에서 −27.8pp로 가장 큰 gap이고, Q 노출 시엔 오히려 +9.4pp (방향 반대).
