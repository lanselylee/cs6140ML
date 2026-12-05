# mBERT Final Experimental Report

CS6140 project · Common 12-pair v4 scope · mBERT track (companion to the XLM-R Final Report)

## Scope and principal findings

This report covers the causal mBERT models trained on the shared `Shared_Phase1_Common12_v4` data: the dual-head baseline and the two single-task controls (switch-only, duration-only). All numbers are computed from saved per-word test predictions (481,277 scored positions, 38,972 true switches) keyed by `(id, word_idx)`; the position set and labels match the XLM-R predictions exactly (Section 0). The mBERT dual-head baseline obtains 73.25% Anticipatory F1 and 65.94% Duration Accuracy, against 73.15% and 66.38% for XLM-R. The pooled-F1 gap is not significant (paired bootstrap 95% CI includes 0), but XLM-R's lower cross-pair σ is: σ(mBERT) − σ(XLM-R) = +0.47 pp [+0.21, +0.73]. As for XLM-R, switch-only training beats multitask on switch F1 and multitask is slightly better on duration.

## 0. Verification checklist

| check | result |
|---|---|
| test positions / true switches | 481,277 / 38,972 (all three mBERT models) |
| test source records | 9,307 |
| `(id, word_idx)` set vs XLM-R predictions | identical for dual-head, switch-only, duration-only, switch-selected multitask: 0 rows only in mBERT, 0 only in XLM-R |
| `sw_true`, `dur_true`, `pair`, `cs_type` vs XLM-R | 0 mismatches |
| re-scored with the group's unmodified `cs_eval.py` | Anticipatory F1 0.732450760620, Duration Accuracy 0.659370830340, 3-type macro 0.959758614826, σ 0.106225350816; every main metric in this report equals cs_eval to < 1e-12 (asserted in `streaming/final_report.py`) |
| XLM-R numbers reproduced from their saved predictions | F1 73.15, duration acc 66.38, Inter/Intra F1 81.66 / 58.71 — same as the XLM-R report |

## 1. Setup

**Model.** `google-bert/bert-base-multilingual-cased` (177,266,693 parameters including the two heads; no pooler). Same code path as our XLM-R reproduction (`streaming/model.py`).

**Causal mask.** The encoder is loaded with `config.is_decoder = True` (and no cross-attention). Hugging Face then adds a lower-triangular look-ahead mask to self-attention, so sub-word *t* attends only to sub-words ≤ *t*. Labels sit on the last sub-word of each word, so the prediction for word *t* sees exactly the prefix x₁…x_t. The trailing `[SEP]` comes after every scored position and is never attended to by them.

**No-peek tests.** (a) Unit test `streaming/tests/test_causal.py`: tiny random XLM-R and mBERT, 3 random sequences of 40 tokens, future tokens replaced at t ∈ {0, 7, 20, 38}; outputs at ≤ t unchanged (tolerance 1e-5), and a bidirectional control fails the same check, so the test is not blind. (b) Real-data test with the trained checkpoint, `streaming/tests/test_nopeek_real.py`: **1,200 test sentences** (100 per pair, all 12 pairs), one random cut word per sentence, 9,755 scored positions compared, CPU fp32. Replacing every sub-word after the cut with random ids changed earlier switch/duration probabilities by at most **0.0e+00 / 0.0e+00** (bit-identical). Cutting the input after word t (pure prefix, as in streaming) changed them by at most **1.1e-06 / 2.1e-06** (fp32 rounding from different matrix shapes).

**Hyper-parameters** (matched to the XLM-R baseline): 3 epochs (14,460 optimizer steps/epoch, 43,380 total), micro-batch 4 × gradient accumulation 4 (effective 16), AdamW lr 2e-5 on all parameters, weight decay 0.01, 3% linear warm-up then linear decay to 0, gradient clipping 1.0, fp16 autocast with GradScaler, dropout 0.1 before the heads, loss = 1·CE_switch + 1·CE_duration (ignore_index −1; duration only at true switches), seed 6130, switch threshold 0.5 (never tuned), windows ≤ 256 sub-words on shared word boundaries.

**Checkpoint selection** (validation only; evaluated every 10,000 steps and at each epoch end):

| model | rule | selected step | val switch F1 | val duration macro-F1 |
|---|---|---|---|---|
| dual-head baseline | max mean(val switch F1, val duration macro-F1) | 40,000 (epoch 3) | 73.48 | 62.01 |
| switch-only | max val switch F1 | 40,000 | 74.63 | N/A |
| duration-only | max val duration macro-F1 | 40,000 | N/A | 61.69 |
| multitask, switch-matched comparator | max val switch F1 within the dual-head run | 43,380 | 73.52 | 61.70 |

The duration-matched multitask comparator (max val duration macro-F1) is also step 40,000, i.e. the reported baseline. A rerun of the dual-head job reproduced the original validation log and test predictions byte for byte.

**Hardware and time.** Kaggle, NVIDIA Tesla T4 (16 GB). Dual-head: 10,359 s ≈ 2 h 53 min of training on one T4 (plus val/test inference). Single-task controls ran on a 2×T4 kernel (~6.2 h wall clock in total); each run took ≈ 10,600–10,700 s of training. Inference for the demo: MacBook Air M2 CPU (see the Demo section).

## 2. Final performance (test)

Columns as in the XLM-R report. `type_macro_accuracy` is given in two versions because the group has not decided: **3-type** = mean switch accuracy over Inter, Intra and Extra-sentential/Tag (what `cs_eval.py` prints); **2-type** = Inter and Intra only (the two types named in the spec).

| model | anticipatory_f1 | duration_accuracy | duration_macro_f1 | type_macro_accuracy (3-type) | type_macro_accuracy (2-type) | pair_mean_f1 | sigma_universality |
|---|---|---|---|---|---|---|---|
| mBERT dual-head baseline | 73.25 | 65.94 | 62.11 | 95.98 | 95.88 | 73.31 | 10.62 |
| mBERT switch-only | 74.53 | N/A | N/A | 96.10 | 95.97 | 74.77 | 9.44 |
| mBERT duration-only | N/A | 65.59 | 61.62 | N/A | N/A | N/A | N/A |
| *XLM-R dual-head baseline (reference)* | 73.15 | 66.38 | 61.47 | 95.86 | 95.73 | 73.40 | 10.15 |

Supplementary (dual-head): precision 81.28%, recall 66.65%, FP 5,981, FN 12,996. Switch-only: precision 80.81%, recall 69.15%, FP 6,400, FN 12,023. XLM-R dual-head: precision 78.56%, recall 68.45%. mBERT is the more conservative model (higher precision, lower recall).

## 3. Single-task controls

Each control starts from the original pretrained mBERT weights and uses the same data, split, tokenizer, causal mask, hyper-parameters, seed and 3-epoch budget. The inactive head is frozen and excluded from the loss and the optimizer; its outputs are reported as N/A. Comparators use the task-matched selection rule: switch → multitask checkpoint with max val switch F1 (step 43,380); duration → max val duration macro-F1 (step 40,000).

| split | task | metric | multitask | single_task | multitask_minus_single_pp |
|---|---|---|---|---|---|
| val | switch | switch_f1 | 0.735215 | 0.746258 | -1.104381 |
| val | switch | switch_accuracy | 0.960734 | 0.961658 | -0.092386 |
| val | duration | duration_accuracy | 0.658170 | 0.657038 | +0.113180 |
| val | duration | duration_macro_f1 | 0.620059 | 0.616924 | +0.313484 |
| test | switch | switch_f1 | 0.732640 | 0.745261 | -1.262094 |
| test | switch | switch_accuracy | 0.960592 | 0.961721 | -0.112825 |
| test | duration | duration_accuracy | 0.659371 | 0.655932 | +0.343837 |
| test | duration | duration_macro_f1 | 0.621092 | 0.616151 | +0.494066 |

Paired record-level bootstrap on test (Section 5 method): switch-only minus multitask switch F1 = +1.26 pp [+1.04, +1.46]; σ difference -1.11 pp [-1.38, -0.86]. Switch-only is better on all 12 pairs.

**Does multitask learning improve burstiness prediction?** Only slightly: the multitask model's duration accuracy is +0.34 pp and macro-F1 +0.49 pp above duration-only on test (≈ 134 more of 38,972 switches correct; same sign on val), but it costs 1.26 pp of switch F1, a difference whose 95% CI excludes 0. This reproduces the XLM-R direction (+0.30 / +0.24 pp duration, −1.19 pp switch); with one seed the duration gain is not established as significant.

## 4. Universality

Switch F1 (%) per language pair, test split. σ is the population standard deviation (ddof = 0) of the 12 values.

| pair | XLM-R dual-head | mBERT dual-head | mBERT switch-only |
|---|---|---|---|
| Arabic-English | 74.95 | 75.13 | 75.90 |
| Chinese-English | 71.39 | 72.44 | 73.93 |
| French-English | 82.73 | 82.87 | 83.29 |
| German-English | 78.75 | 78.42 | 80.01 |
| Hindi-English | 70.76 | 70.22 | 72.65 |
| Italian-English | 80.21 | 80.28 | 81.17 |
| Japanese-English | 79.96 | 80.30 | 80.78 |
| Korean-English | 84.69 | 85.06 | 85.25 |
| Malay-English | 65.54 | 64.89 | 66.75 |
| Philippines-English | 45.85 | 44.25 | 49.18 |
| Russian-English | 67.08 | 66.96 | 68.85 |
| Spanish-English | 78.85 | 78.94 | 79.45 |
| **pooled F1** | 73.15 | 73.25 | 74.53 |
| **12-pair mean F1** | 73.40 | 73.31 | 74.77 |
| **σ (ddof=0)** | 10.15 | 10.62 | 9.44 |

XLM-R vs mBERT summary:

| configuration | XLM-R pooled F1 | XLM-R 12-pair mean | XLM-R σ | mBERT pooled F1 | mBERT 12-pair mean | mBERT σ |
|---|---|---|---|---|---|---|
| dual-head | 73.15 | 73.40 | 10.15 | 73.25 | 73.31 | 10.62 |
| switch-only | 74.34* | 74.57* | 9.86* | 74.53 | 74.77 | 9.44 |

\* From the XLM-R report; to be confirmed by the XLM-R owner (we do not have the XLM-R switch-only predictions, so these three values are not recomputed here and no bootstrap is run for the switch-only comparison).

Both backbones rank the pairs almost identically (best Korean-English, worst Philippines-English); mBERT is slightly ahead on 7 of 12 pairs but further behind on the weakest ones (Philippines, Malay, Hindi), which is why its σ is higher. Removing the duration task lowers mBERT's σ by about 1.1 pp and lifts the weakest pair most (Philippines-English +4.93 pp vs dual-head).

## 5. Bootstrap confidence intervals

Method (`streaming/bootstrap_ci.py`): the unit of resampling is the **source record** (the `id` prefix before `:s<k>`; 9,307 test records, 481,277 positions). Each draw samples 9,307 records with replacement and keeps both models **paired** on the same words; per-pair TP/FP/FN counts are summed and F1 and σ recomputed. 2,000 draws (seed 0), 95% **percentile** interval (2.5th–97.5th). This covers test-set sampling only, not training randomness (one seed per model).

| statistic | observed | 95% CI |
|---|---|---|
| pooled switch F1, mBERT − XLM-R | +0.09 pp | [-0.11, +0.31] |
| 12-pair mean F1, mBERT − XLM-R | -0.08 pp | [-0.29, +0.13] |
| σ, mBERT − XLM-R | +0.47 pp | [+0.21, +0.73] |
| σ XLM-R | +10.15 pp | [+9.67, +10.72] |
| σ mBERT | +10.62 pp | [+10.12, +11.25] |

The pooled-F1 difference is indistinguishable from zero; the σ difference is not, so by the spec's universality criterion XLM-R is the more uniform backbone, by about half a percentage point.

## 6. Performance by cs_type

cs_type is a **record-level** label (a record tagged Intersentential can still contain an intra-sentence switch). Switch metrics at threshold 0.5; duration accuracy at true switches only.

| cs_type | positions | true switches | model | switch F1 | precision | recall | switch accuracy | duration accuracy |
|---|---|---|---|---|---|---|---|---|
| Inter | 192,322 | 10,612 | mBERT dual-head | 82.59 | 86.12 | 79.34 | 98.15 | 81.29 |
| Inter | 192,322 | 10,612 | mBERT switch-only | 83.13 | 85.69 | 80.71 | 98.19 | N/A |
| Inter | 192,322 | 10,612 | mBERT duration-only | N/A | N/A | N/A | N/A | 80.96 |
| Inter | 192,322 | 10,612 | XLM-R dual-head | 81.66 | 83.82 | 79.62 | 98.03 | 81.47 |
| Intra | 170,049 | 15,154 | mBERT dual-head | 58.34 | 69.63 | 50.20 | 93.61 | 52.96 |
| Intra | 170,049 | 15,154 | mBERT switch-only | 60.46 | 69.23 | 53.66 | 93.75 | N/A |
| Intra | 170,049 | 15,154 | mBERT duration-only | N/A | N/A | N/A | N/A | 52.71 |
| Intra | 170,049 | 15,154 | XLM-R dual-head | 58.71 | 66.79 | 52.37 | 93.43 | 51.46 |
| Tag | 118,906 | 13,206 | mBERT dual-head | 81.34 | 88.40 | 75.33 | 96.16 | 68.49 |
| Tag | 118,906 | 13,206 | mBERT switch-only | 82.63 | 88.32 | 77.63 | 96.38 | N/A |
| Tag | 118,906 | 13,206 | mBERT duration-only | N/A | N/A | N/A | N/A | 68.04 |
| Tag | 118,906 | 13,206 | XLM-R dual-head | 81.66 | 85.79 | 77.92 | 96.11 | 71.36 |

Intra-sentential switches are the hard case for both backbones: dual-head mBERT reaches 58.34% F1 there (recall 50.20%) vs 82.59% for Inter. Switch-only training helps Intra most (+2.12 pp F1). High switch accuracy (≥ 93%) is driven by the 92% non-switch majority, which is why F1 is the informative column.

## 7. Duration

Per-class F1 (%) at all true test switches (regardless of the switch prediction):

| model | 1–2 words | 3–6 words | 7+ words | accuracy | macro-F1 |
|---|---|---|---|---|---|
| mBERT dual-head | 71.89 | 40.91 | 73.53 | 65.94 | 62.11 |
| mBERT duration-only | 71.26 | 40.09 | 73.49 | 65.59 | 61.62 |
| XLM-R dual-head | 72.61 | 37.69 | 74.12 | 66.38 | 61.47 |

Confusion matrix, mBERT dual-head (rows = true, columns = predicted):

| true \ pred | 1–2 | 3–6 | 7+ | total |
|---|---|---|---|---|
| 1–2 | 10,824 | 1,986 | 1,492 | 14,302 |
| 3–6 | 3,030 | 3,401 | 2,858 | 9,289 |
| 7+ | 1,957 | 1,952 | 11,472 | 15,381 |

Confusion matrix, mBERT duration-only (rows = true, columns = predicted):

| true \ pred | 1–2 | 3–6 | 7+ | total |
|---|---|---|---|---|
| 1–2 | 10,727 | 2,019 | 1,556 | 14,302 |
| 3–6 | 3,062 | 3,292 | 2,935 | 9,289 |
| 7+ | 2,015 | 1,822 | 11,544 | 15,381 |

The middle bin (3–6 words) is the weak class for every model: it is confused in both directions, while short insertions and long stretches are recognised far more reliably.

## 8. Qualitative analysis (Chinese–English)

> **Pending the XLM-R owner's case ids.** The four cases in `Case_Analysis.html` were not available to us, so the cases below are stand-ins chosen by the same four descriptions, **using XLM-R's predictions only** (shortest matching sentence; mBERT never influenced the choice). Once the exact ids arrive, run `python streaming/qualitative.py --cases <id>@<word_idx> ...` to regenerate this section for those positions.

### A success at sentence boundary — `zh:4329:s0`, word 5

Visible prefix: `你 知道《 阿荣 与 阿玉》 吗？` → unseen continuation: `so interesting! …` · true switch = 1 · P(switch) XLM-R **0.8399**, mBERT **0.6437**

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 你 | zh | 0 | 0.0009 | 0.0003 |
| 1 | 知道《 | zh | 0 | 0.0473 | 0.0179 |
| 2 | 阿荣 | zh | 0 | 0.0119 | 0.0114 |
| 3 | 与 | zh | 0 | 0.0539 | 0.0723 |
| 4 | 阿玉》 | zh | 0 | 0.0161 | 0.0025 |
| 5 | 吗？ ← t | zh | 1 | 0.8399 | 0.6437 |
| 6 | so | en | 0 | 0.0029 | 0.0088 |
| 7 | interesting! | en | – |  |  |

### B false alarm at sentence boundary — `zh:6459:s7`, word 5

Visible prefix: `"He really stood out, didn't he?` → unseen continuation: `His contribution was …` · true switch = 0 · P(switch) XLM-R **0.7322**, mBERT **0.4228**

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | "He | en | 0 | 0.0022 | 0.0017 |
| 1 | really | en | 0 | 0.0087 | 0.0026 |
| 2 | stood | en | 0 | 0.0066 | 0.0034 |
| 3 | out, | en | 0 | 0.4898 | 0.3777 |
| 4 | didn't | en | 0 | 0.0009 | 0.0005 |
| 5 | he? ← t | en | 0 | 0.7322 | 0.4228 |
| 6 | His | en | 0 | 0.0015 | 0.0006 |
| 7 | contribution | en | 0 | 0.0138 | 0.0170 |
| 8 | was | en | 0 | 0.0033 | 0.0045 |
| 9 | crucial | en | 0 | 0.0563 | 0.0463 |
| 10 | to | en | 0 | 0.0055 | 0.0035 |
| 11 | our | en | 0 | 0.0016 | 0.0008 |
| 12 | win." | en | – |  |  |

### C missed switch after 'but' — `zh:34:s2`, word 6

Visible prefix: `武汉三镇 的 防守 也 很 强， but` → unseen continuation: `长春 still managed …` · true switch = 1 · P(switch) XLM-R **0.0310**, mBERT **0.0204**

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 武汉三镇 | zh | 0 | 0.0026 | 0.0018 |
| 1 | 的 | zh | 0 | 0.0058 | 0.0050 |
| 2 | 防守 | zh | 0 | 0.0024 | 0.0011 |
| 3 | 也 | zh | 0 | 0.0007 | 0.0004 |
| 4 | 很 | zh | 0 | 0.0165 | 0.0039 |
| 5 | 强， | zh | 1 | 0.6068 | 0.3179 |
| 6 | but ← t | en | 1 | 0.0310 | 0.0204 |
| 7 | 长春 | zh | 1 | 0.0103 | 0.0259 |
| 8 | still | en | 0 | 0.0229 | 0.0049 |
| 9 | managed | en | 0 | 0.0413 | 0.0049 |
| 10 | to | en | 0 | 0.0039 | 0.0032 |
| 11 | score. | en | – |  |  |

### D missed short insertion after 'the' — `zh:1590:s3`, word 13

Visible prefix: `未来 的 外交 策略 必须 保持 灵活 和 审慎， so I will weigh the` → unseen continuation: `利弊 carefully before …` · true switch = 1 · P(switch) XLM-R **0.0011**, mBERT **0.0009**

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 未来 | zh | 0 | 0.0048 | 0.0148 |
| 1 | 的 | zh | 0 | 0.0226 | 0.0395 |
| 2 | 外交 | zh | 0 | 0.0012 | 0.0007 |
| 3 | 策略 | zh | 0 | 0.0133 | 0.0177 |
| 4 | 必须 | zh | 0 | 0.0111 | 0.0077 |
| 5 | 保持 | zh | 0 | 0.0631 | 0.0440 |
| 6 | 灵活 | zh | 0 | 0.0075 | 0.0291 |
| 7 | 和 | zh | 0 | 0.0379 | 0.0117 |
| 8 | 审慎， | zh | 1 | 0.7510 | 0.5523 |
| 9 | so | en | 0 | 0.0089 | 0.0102 |
| 10 | I | en | 0 | 0.0006 | 0.0006 |
| 11 | will | en | 0 | 0.0002 | 0.0001 |
| 12 | weigh | en | 0 | 0.0005 | 0.0017 |
| 13 | the ← t | en | 1 | 0.0011 | 0.0009 |
| 14 | 利弊 | zh | 1 | 0.0121 | 0.0491 |
| 15 | carefully | en | 0 | 0.0170 | 0.0121 |
| 16 | before | en | 1 | 0.0045 | 0.0052 |
| 17 | 做出 | zh | 0 | 0.0097 | 0.0134 |
| 18 | 最终 | zh | 0 | 0.0058 | 0.0060 |
| 19 | 决定。 | zh | – |  |  |

Do the two models fail in the same place? Over all Chinese–English test positions of each category:

| category | positions | mBERT makes the same decision as XLM-R | mean P XLM-R | mean P mBERT |
|---|---|---|---|---|
| A success at sentence boundary | 1,077 | 1,070 (99.35%) | 0.9695 | 0.9650 |
| B false alarm at sentence boundary | 35 | 32 (91.43%) | 0.8815 | 0.8335 |
| C missed switch after 'but' | 3 | 3 (100.00%) | 0.0173 | 0.0167 |
| D missed short insertion after 'the' | 1 | 1 (100.00%) | 0.0011 | 0.0009 |

Over all 53,728 Chinese–English positions, XLM-R makes 2,219 errors and mBERT 2,013; 1,654 are shared (74.54% of XLM-R's errors, 82.17% of mBERT's). The two backbones largely fail at the same places: both fire on sentence-final punctuation (including false alarms where the next sentence stays in the same language) and both give near-zero probability to a switch right after a function word such as *but* or *the*. mBERT's probabilities at sentence boundaries are slightly lower on average, consistent with its higher precision and lower recall. Cases are illustrative, not a random sample; labels are silver.

## 9. Figures

![Switch loss: dual-head vs switch-only (train smoothed over 25 log points; val = full-set mean).](figures/fig_switch_loss.png)

*Switch loss: dual-head vs switch-only (train smoothed over 25 log points; val = full-set mean).*

![Duration loss: dual-head vs duration-only.](figures/fig_duration_loss.png)

*Duration loss: dual-head vs duration-only.*

![Per-pair switch F1, XLM-R vs mBERT dual-head.](figures/fig_pair_f1_models.png)

*Per-pair switch F1, XLM-R vs mBERT dual-head.*

![Single-task controls: multitask − single-task (pp), val and test.](figures/fig_single_task.png)

*Single-task controls: multitask − single-task (pp), val and test.*

## Demo (streaming simulation)

`streaming/demo.py` reads text word by word and, after each word, runs the model on the prefix only and prints P(switch next) and the anticipated duration bin. It reuses Phase 1 segmentation (jieba for Chinese, fugashi for Japanese) and was checked to reproduce the saved test probabilities (e.g. `zh:34:s2`, all 11 scored words equal to 4 decimals).

```bash
cd streaming
python demo.py --run ../runs/kaggle_weights/runs/mbert_multi --device cpu \
    --text "我今天下午有一个 meeting，然后 we can grab lunch together 如果你有空的话。"
```

CPU speed (MacBook Air M2, fanless, fp32, prefix re-encoded at every word, no KV cache): **≈ 33–39 ms per word** when run back-to-back on 15–20-word sentences, 45 ms/word mean on a 120-word input, up to ~70 ms/word when the words are paced with `--delay`. Model loading takes a few seconds. Outputs of the three prepared prefixes (zh–en, es–en, fr–en) are in `results/phase2/final/demo_outputs.txt`; a 27-second replay video of a real CPU run is `results/phase2/final/demo_cpu.mp4`.

## 10. Limitations

- **One seed (6130) per model.** Bootstrap intervals cover test sampling only, not training variance; the small duration gain of multitask and the mBERT–XLM-R F1 gap could change with another seed.
- **Silver labels.** Word languages come from automatic script / word-frequency rules; no manual audit of label accuracy. Errors at language-ambiguous words (names, numbers, loanwords) count against the model.
- **cs_type is record-level**, inherited from the source record, not an event-level label of each switch; the by-type tables compare record groups, not switch types.
- **No decoder model.** The planned Qwen2.5-3B (decoder-only) comparison was not run, so the report compares two encoder backbones made causal with a mask, not encoder vs decoder paradigms.
- SwitchLingua is a synthetic (LLM-generated) dataset; no claim is made about real conversational speech or text.
- XLM-R switch-only summary numbers are taken from the teammate's report, not recomputed.

## Files

`results/phase2/final/`: `performance_mbert_{dual_head,switch_only,duration_only}.json` (team format), `metrics_all.json` (every number above, unrounded), `per_pair_f1.csv`, `bootstrap_*.json`, `qualitative.{json,md}`, `nopeek_real.json`, `demo_outputs.txt`, `demo_cpu.mp4`, `figures/`. Predictions: `results/phase2/mbert/preds_{val,test}.csv.gz`, `results/phase2/single_task/*/preds_*.csv.gz`.
