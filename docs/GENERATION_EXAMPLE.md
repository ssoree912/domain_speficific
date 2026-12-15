# 문제 하나가 만들어지는 과정: 일반 데이터 문단 + seed 캔버스 (M2p95h)

2026-12-15. 실제 학습 데이터의 문제 하나(`naive-01608`, 일반 데이터 2번째 1k)를 처음부터 끝까지 따라간다.
캔버스는 그때와 같은 난수로 다시 재현했고, 출력은 실제 파일(`data/synth/aug_naive_lladam2p95hx2/`)에서 가져왔다.

```
GSM8K train ──(무작위 100개)──> seed 100개 ──┬─> 예시 3개 ─────────┐
                                            └─> seed D 1개 ──┐    │
CoT-Collection ──(서술문 18,823개)──(GSM8K와 가까운 순)──> 문단 1개 ─┤
                                                             │    │
                               [프롬프트: 예시 3개 + 문단 + 지시] [캔버스: seed D, 95% 가림]
                                                             │
                                         LLaDA가 빈칸을 채움 (64단계)
                                                             │
                              정리 → 필터 → LLaDA 라벨 → 학습 데이터 (Alpaca)
```

이름 M2p95h: **M**aterial(문단을 소재로) · **2**번 방식(seed를 캔버스에) · **p**rofile(가까운 문단) · **95**% 가림 · **h**ard(3단계 이상 지시).
실행 설정은 `llada_M2p95h:mat=1,b_rho=0.95,mplan=1,hard=1`이다(`scripts/probes/llada_diversity_methods.py`).

---

## 1. 재료 정하기

문제마다 번호(uid)가 있고, 번호가 재료 세 가지를 정한다. 같은 번호는 언제 다시 돌려도 같은 재료를 받는다.

### 1.1 GSM8K seed 100개

- GSM8K train 7,473문제에서 무작위로 100개를 한 번 뽑았다(`scripts/make_seeds.py`, `sample(n=100, random_state=0)`).
- 유형을 골라 뽑지 않았고, test 문제는 쓰지 않았다. 결과: `data/seeds/gsm8k.jsonl`.
- B(seed만 쓰는 쪽)와 일반 데이터 쪽이 같은 100개를 쓴다.

### 1.2 예시 3개와 seed D

| 재료 | 정하는 방법 | naive-01608 |
|---|---|---|
| 예시 3개 | 100개 중 무작위 3개를 고정된 난수열로 미리 정해 둠. uid 0–1,249는 `data/synth/aug_naive`의 Naive 프롬프트, 그 뒤는 `more_prompts`(`random.Random(1250)`) | gsm8k-4982, 7417, 3677 |
| seed D | 예시 3개를 뺀 97개 중 하나, 번호를 난수 씨앗으로(`random.Random(uid).choice`) | gsm8k-4196 |

예시 3개는 프롬프트에, seed D는 캔버스에 들어간다. B도 같은 번호에서는 같은 예시와 같은 seed D를 쓴다.

### 1.3 문단 1개

번호마다 미리 배정해 둔 문단 하나를 쓴다(`data/synth/probe_methods/material_plan_profile.jsonl`).
같은 문단을 두 번 쓰지 않는다. 어떻게 골랐는지는 2절.

naive-01608의 문단(Taskmaster, 점수 0.348):
> Hey, I'd like to place an order for carryout at pizza king. Which Pizza King, I see you are in kokomo, would you like
> Pizza King south or Pizza King North? Pizza king south please! Great, what would you like to order I'd like to order
> a 16 inch royal feast please.

---

## 2. "GSM8K와 가까운 순"으로 문단 고르기 (`scripts/probes/material_plan.py --select profile`)

### 2.1 후보 풀: 서술문만

CoT-Collection 184만 건 → 수학·의료·금융·코드 제거 153만 건(`filter_general.py`, 10월) → 아래 조건을 모두 만족하는 **18,823개**.

- 30–140단어, ASCII, 문장 끝(. 또는 !)이 있음
- 지시문 단어가 없음: task, answer, options, question, passage, classify, summarize, following, … (`INSTR`)

대부분의 CoT-Collection 입력은 "다음을 분류하라 / Options: A…" 같은 과제 지시문이라 이야기 소재가 없어서 뺀다.
남은 문단은 문장 끝에서 90단어 안으로 자른다.

### 2.2 점수: 가장 가까운 seed 5개와의 평균 cos

1. 문단과 seed 100개를 문장 임베딩 모델(all-mpnet-base-v2)로 벡터로 바꾼다.
2. 문단마다 seed 100개와 cos 유사도를 계산하고, 가장 높은 5개의 평균을 점수로 한다.
3. GSM8K **test**는 쓰지 않는다. 데이터를 만들 때는 test가 무엇인지 모른다고 보기 때문이다(2026-12-15 사용자 결정).
   - 전에는 test 문제와 cos 0.7을 넘는 문단을 뺐는데, 빠진 문단이 0개였다. 그래서 이 단계를 없애도 지금 쓰는 문단 계획은 그대로다.

PANGEA가 일반 데이터를 도메인 프로파일로 고르는 것과 같은 생각이고, 여기서는 프로파일이 seed 100개다.

순위를 매기는 대상은 **문단**(18,823개)이다. seed가 아니다.
문단 하나에서 cos 값 100개(seed마다 하나)가 나오고, 그중 큰 5개의 평균이 그 문단의 점수 한 개가 된다. 이 점수로 문단을 줄 세운다.

| 문단 | 큰 5개 | 큰 5개 평균 (점수) | 최댓값 | 100개 평균 |
|---|---|---|---|---|
| 피자 주문 (naive-01608) | 0.485, 0.377, 0.300, 0.293, 0.283 | 0.348 | 0.485 | 0.152 |
| Linda 엄마 생일 (naive-01851) | 0.612, 0.557, 0.538, 0.530, 0.528 | 0.553 | 0.612 | 0.405 |
| 스타벅스 주문 (naive-08914) | 0.184, 0.170, 0.167, 0.158, 0.150 | 0.166 | 0.184 | 0.057 |

- 최댓값 하나만 쓰면 seed 한 문제와 우연히 닮은 문단도 높게 나온다.
- 100개를 다 평균하면 그 문단과 상관없는 seed 95개가 점수를 끌어내린다. 그러면 어느 seed와도 조금씩 닮은 평범한 문단이 위로 온다.
- 큰 5개 평균은 그 사이다. "seed 몇 문제와 확실히 가까운가"를 본다.
- 5라는 숫자는 다른 값과 비교해 고른 것이 아니다.

naive-01608 문단의 가장 가까운 seed 5개 (평균 0.348):

| seed | cos | 문제 앞부분 |
|---|---|---|
| gsm8k-4583 | 0.485 | Ruby was going to order pizza for dinner. Her son would only eat pepperoni pizza… |
| gsm8k-4664 | 0.377 | Phill had some friends over for pizza. He opens the pizza box… |
| gsm8k-771 | 0.300 | Jimmy decides to make sandwiches for a picnic… |
| gsm8k-4982 | 0.293 | Lee had $10 and his friend had $8. They went to a restaurant… |
| gsm8k-6321 | 0.283 | Laura loves to cook. One day she decided to make dinner… |

점수가 보는 것은 **소재가 비슷한지**(피자, 주문, 식사, 돈)이다. 수학 구조는 보지 않는다.

| | 문단 | 점수 |
|---|---|---|
| 가장 높은 것 | (RACE) Linda의 엄마 생일이자 스승의 날, 형제들이 선물을 산다… | 0.553 |
| 쓰인 것 중 가장 낮은 것 | (Taskmaster) 스타벅스 음료 주문 대화(그란데, 디카페인, 크루아상…) | 0.166 |
| 풀 전체 평균 | | 0.206 |

### 2.3 순위 → 번호 배정

| 일반 데이터 | 번호(uid) | 어디서 가져왔나 | 평균 점수 |
|---|---|---|---|
| 1번째 1k | 0–1,599 | 상위 3,200개를 섞어(seed 0) 앞 1,600개 | 0.368 |
| 2번째 1k | 1,600–2,899 | 같은 3,200개의 나머지 | 0.368 |
| 3번째 1k | 2,900–4,199 | 순위 3,200–5,199를 섞어(seed 1) 1,000개 | 0.294 (uid 3,200–4,199) |
| 4–8번째 1k (10k) | 4,200–10,699 | 아직 안 쓴 것 중 순위로 다음 6,500개를 섞어(seed 2) | 0.227 |

- 상위 2배수를 섞어 쓰는 것은 가장 seed 같은 문단만 쓰지 않기 위해서다.
- 1k를 만들 때 프롬프트 1,300–1,600개를 쓰므로(필터에서 일부가 빠짐) 번호 범위가 1,000보다 넓다.
- 10k로 늘리면서 순위가 많이 내려갔다. 풀이 18,823개로 작기 때문이다.

---

## 3. 프롬프트

예시 3개, 문단, 지시를 이 틀(`MATERIAL_HARD`)에 넣고 LLaDA의 대화 형식(chat template)으로 감싼다. naive-01608에 실제로 들어간 프롬프트:

```text
Here are examples of grade-school math word problems:

Example 1: Lee had $10 and his friend had $8. They went to a restaurant where they ordered chicken wings for $6 and a
chicken salad for $4. They also got 2 sodas for $1.00 each. The tax came to $3. How much change should they have
received in total?

Example 2: Max fills up water balloons for 30 minutes at a rate of 2 water balloons every minute. Max's friend Zach
fills up water balloons for 40 minutes at a rate of 3 water balloons every minute. In the process, 10 of the water
balloons pop on the ground. How many filled water balloons do Max and Zach have in total?

Example 3: A pumpkin patch allows people to come pick pumpkins to carve in the fall every year. They charge $3 per
person for a pumpkin. The remaining pumpkins get turned into cans of pie filling, 3 pumpkins to a can. They grew 83
pumpkins this year and made $96 selling pumpkins for carving. How many cans of pie filling will the pumpkin patch
produce?

Here is a passage on another topic:
"""
Hey, I'd like to place an order for carryout at pizza king. Which Pizza King, I see you are in kokomo, would you like
Pizza King south or Pizza King North? Pizza king south please! Great, what would you like to order I'd like to order
a 16 inch royal feast please.
"""

Write one new grade-school math word problem in the same style and of similar difficulty, set in the situation of
the passage: use its people, places, objects or events. Do not copy the passage. It must be different from the
examples, state every number it needs, and have a single numeric answer. Solving it must take at least three
calculation steps, each using the result of an earlier step.
Output only the problem.
```

(실제 문자열은 한 줄로 이어진다. 여기서는 읽기 좋게 줄을 바꿨다.)

B의 프롬프트(`NAIVE`, `scripts/baselines_gen.py`)는 같은 예시 3개에 "Write one new grade-school math word problem in the same
style and of similar difficulty. It must be different from the examples, state every number it needs, and have a single
numeric answer. Output only the problem."뿐이다. 문단도, 3단계 지시도 없다.

---

## 4. 생성 캔버스: 무엇이고 어떻게 까나

### 4.1 캔버스란

- GPT 같은 자기회귀 모델은 왼쪽부터 한 토큰씩 이어 쓴다.
- LLaDA는 답 자리 **128칸을 먼저 [MASK]로 만들어 두고**, 그 빈칸들을 여러 단계에 걸쳐 채운다. 이 128칸이 생성 캔버스다.

```
[프롬프트 토큰 …] [▒ ▒ ▒ ▒ ▒ ▒ ▒ ▒ ▒ ▒ … 128칸 … ▒ ▒ ▒]
                  └────────── 생성 캔버스 ──────────┘
```

보통(Naive)은 128칸이 전부 빈칸이다. 우리는 여기에 seed D를 미리 깐다.

### 4.2 까는 방법

1. seed D 문제를 LLaDA 토크나이저로 토큰으로 바꾼다. naive-01608은 45토큰이다(최대 120토큰에서 자름).
2. 캔버스 앞 45칸에 그 토큰을 순서대로 놓는다. 46–128번째 칸은 빈칸 그대로다.
3. **토큰마다 따로 주사위를 굴려 확률 ρ로 가린다.** M2p95h는 ρ = 0.95, B는 0.85다.
   - 기준은 무작위뿐이다. 숫자, 이름, 단어 뜻은 보지 않는다(`random.Random(0)` 난수열).
   - 그래서 남는 토큰이 단어 조각("ile")일 수도 있다.
4. 남은 토큰은 고정된다. LLaDA는 이미 놓인 토큰을 바꾸지 않으므로 그 칸은 끝까지 그대로다.

### 4.3 naive-01608의 실제 캔버스 (▒ = 빈칸)

seed D(gsm8k-4196, 45토큰):
> A gecko lays 30 eggs per year. 20 percent of them are infertile, and a third of the remaining eggs will not hatch due to
> calcification issues. How many eggs actually hatch?

| | 남은 토큰 | 캔버스 앞 45칸 (뒤에 빈칸 83개가 더 있음) |
|---|---|---|
| B (ρ 0.85) | 9개 | `▒ ge▒▒▒▒▒▒▒ year.▒▒▒▒▒▒▒▒ertile▒▒▒▒▒▒▒ eggs▒▒ hatch▒▒▒ification▒▒▒▒▒ eggs▒▒▒` |
| M2p95h (ρ 0.95) | 2개 | `▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ile▒▒▒▒▒▒▒ eggs▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒` |

같은 번호, 같은 난수라서 ρ 0.95에서 남은 토큰은 ρ 0.85에서 남은 토큰의 일부다.

### 4.4 왜 95%인가

- 85%로 가리면 남은 seed 단어가 문제를 끌고 가서, 문단을 쓴 문제가 27%뿐이었다(128개 프로브).
- 95%로 가리자 60%로 올랐다.
- 그래도 캔버스를 다 비우지 않는 것은 seed가 문제 형태를 붙잡아 두게 하려는 것이다.
- seed D를 캔버스 대신 프롬프트의 4번째 예시로 넣고 캔버스를 비우면(M1p), 만든 문제가 실제 GSM8K와 쉽게 구분됐다. 실제와 합성 문제를 가르는 분류기의 AUC가 0.86이었고, M2p95는 0.72였다.

---

## 5. 빈칸 채우기 (디코딩)

| 설정 | 값 |
|---|---|
| 캔버스 길이 | 128 |
| 블록 | 32칸씩 4개, 왼쪽 블록부터 |
| 단계 | 모두 64단계 = 블록마다 16단계 |
| 온도 | 1.0 (top-k, top-p 없음) |

블록 하나 안에서 단계마다:
1. 모델이 블록의 빈칸 전부에 대해 다음 토큰 확률을 낸다.
2. 칸마다 그 확률에서 후보 토큰 하나를 뽑는다(Gumbel-max, 온도 1.0).
3. 후보의 확률을 그 칸의 확신으로 보고, **빈칸 중 확신이 가장 큰 몇 칸만** 후보로 채운다. 몇 칸인지는 블록의 빈칸 수를 16단계에 고르게 나눈 수다.
4. 채운 칸과 미리 깐 seed 토큰은 다시 바꾸지 않는다.

문제가 128칸보다 짧게 끝나면 나머지 칸은 끝 토큰으로 채워지고, 디코딩할 때 빠진다.

블록 32는 LLaDA 참고 코드(`generate.py`의 `main()`)를 따른 것이다. 블록 없이(128칸 한 번에) 만든 128 프로브와 비교했지만 블록 32를 유지했다(2026-12-15, `docs/LLADA_ONLY_PLAN.md` "블록 없이 생성하기").
- B는 다양성이 그대로였다.
- M2p95h는 조금 더 퍼졌지만, 늘어난 몫이 잘린 문장과 숫자 없는 독해 문제였다. 필터 뒤에는 차이가 없었다.

naive-01608의 실제 출력:

| | 출력 |
|---|---|
| B | A gecko lays 12 eggs each year. If 5 of the eggs are infertile, and 4 of the fertile eggs do not hatch due to calcification, how many of the eggs will hatch? |
| M2p95h | Pizza King is hosting a special promotion where customers can order a unique dish called " "Egg-Nile Pie," which includes 12 eggs and 3 slices of hexagonal pie. A customer is ordering 4 Egg-Nile Pies, and each Egg-Nile Pie is $15.00. How much will the total cost of the Egg-Nile Pies be? |

- **B:** 남은 토큰(gecko, year, infertile, hatch…)이 많아서 seed D와 구조가 같고 숫자만 바뀐 문제가 나왔다. B를 늘릴수록 겹침이 커지는 이유다(1k를 더할 때마다 23% → 34% → 44% → 46%).
- **M2p95h:** 이야기는 문단에서 왔다(Pizza King, 주문). 고정된 `eggs`는 "알 12개"로 들어갔고, `ile`는 "Egg-N**ile** Pie"라는 이름에 흡수된 것으로 보인다.

---

## 6. "3단계 이상"은 어떻게 지정하나: LLaDA에게 말로만

- **프롬프트 문장 하나가 전부다.** "Solving it must take at least three calculation steps, each using the result of an earlier step."
- 디코딩에 제약을 걸지도 않고, 생성할 때 검사하지도 않는다.
- **효과는 나중에 잰다.** LLaDA 라벨(풀이)에서 계산 줄(`숫자 … = 숫자`)을 센다.

| 데이터 | 계산 2줄 이하 비율 | 계산 줄 평균 |
|---|---|---|
| M2p95 (지시 없음, 128개 프로브) | 0.61 | |
| M2p95h (지시 있음, 128개 프로브) | 0.48 (차이 −0.12 [−0.28, +0.03], 유의하지 않음) | 2.44 |
| B (128개 프로브) | 0.47 | 2.89 |
| M2p95h 학습 데이터 1–4번째 1k | | 2.52–2.60 |
| B 학습 데이터 2–5번째 1k | | 2.70–2.74 |
| 실제 GSM8K 1k | 0.30 | |

- 말로 시키는 것만으로는 B 수준에 겨우 닿고, 실제 GSM8K보다는 여전히 쉽다.
- 부작용: 지시를 붙이자 LLaDA가 문제 뒤에 풀이를 이어 쓰는 경우가 생겨서(128개 중 29개), 물음표 뒤에 "Solution / Answer / Step…"이 오면 잘라낸다(`cut_solution`, M2p95h에만 적용).
- 5절의 "64단계"는 이것과 다른 것이다. 그것은 디코딩이 빈칸을 채우는 횟수이고, 문제의 풀이 단계 수와 관계없다.

---

## 7. 만든 뒤 처리 (B와 같음)

1. **정리:** 프롬프트를 따라 쓴 머리말("Here is a new problem:")을 지우고, 6절의 풀이 꼬리를 자른다.
2. **필터**(`scripts/probes/filter_questions.py`):
   - 형식이 깨진 것을 뺀다: 물음표 없음, 숫자 2개 미만, 12–150단어 밖, 비ASCII, "Example N" 같은 흔적.
   - seed 복사본을 뺀다: 가장 가까운 seed와 cos 0.8 초과.
   - 남은 것 중 앞에서부터 1,100개를 남긴다.
3. **라벨**(`scripts/baselines_gen.py naive --lm llada`): LLaDA가 문제를 받아 풀이를 쓴다.
   - 캔버스는 전부 빈칸(seed를 깔지 않음)이고, 256칸, 32칸 블록, 128단계, 온도 0(무작위성 없음)이다.
   - 답은 "The answer is" 뒤의 수, `\boxed{}`, 마지막 Therefore/So 줄 등에서 뽑는다(`final_answer_loose`).
4. **학습 데이터:** 답이 뽑힌 앞 1,000개를 Alpaca 형식(instruction = 문제, output = 풀이)으로 `train.jsonl`에 저장한다.

naive-01608의 라벨은 "4개"를 "24개"로 잘못 읽어 틀렸다. LLaDA 라벨에는 이런 오류가 섞여 있다.
128개 라벨 점검에서 온도 0 답과 온도 0.7로 한 번 더 푼 답이 같은 비율이 0.67이었다(`scripts/probes/material_label_check.py`).
정답률을 잰 것은 아니고, 라벨이 얼마나 흔들리는지를 보는 대리 지표다.
B와 일반 데이터가 같은 라벨러를 쓰므로 비교는 공정하지만, 절대 점수는 이만큼 손해를 본다.

---

## 8. 학습 세트로 섞기

1k 묶음을 이어 붙이고 완전히 같은 문장만 뺀다. 순서는 학습할 때 섞인다(`scripts/run_scale_5k.sh`, `run_scale_10k.sh`).
섞은 쪽은 B 2k에 M2p95h 1k 묶음을 크기만큼 더한다: 3k는 일반 데이터 33%, 6k는 67%, 10k는 80%.

## 코드 위치

| 단계 | 파일 |
|---|---|
| seed 100개 | `scripts/make_seeds.py` |
| 문단 풀과 점수 | `scripts/probes/material_plan.py` |
| 프롬프트, 캔버스, 디코딩 | `scripts/probes/llada_diversity_methods.py` (`MATERIAL_HARD`, `material_convs`, `generate`) |
| 필터 | `scripts/probes/filter_questions.py` |
| 라벨 | `scripts/baselines_gen.py` |
| 1k 묶음과 학생 | `scripts/run_scale_5k.sh`, `scripts/run_scale_10k.sh` |
