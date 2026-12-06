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
| switch-only | 74.34 | 74.57 | 9.86 | 74.53 | 74.77 | 9.44 |

XLM-R switch-only values are from the XLM-R report (confirmed by the XLM-R owner); we do not have those predictions, so no bootstrap is run for the switch-only comparison.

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

| cs_type | positions | true switches | switch rate | never-switch accuracy | model | switch F1 | precision | recall | switch accuracy | duration accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| Inter | 192,322 | 10,612 | 5.52 | 94.48 | mBERT dual-head | 82.59 | 86.12 | 79.34 | 98.15 | 81.29 |
| Inter | 192,322 | 10,612 | 5.52 | 94.48 | mBERT switch-only | 83.13 | 85.69 | 80.71 | 98.19 | N/A |
| Inter | 192,322 | 10,612 | 5.52 | 94.48 | mBERT duration-only | N/A | N/A | N/A | N/A | 80.96 |
| Inter | 192,322 | 10,612 | 5.52 | 94.48 | XLM-R dual-head | 81.66 | 83.82 | 79.62 | 98.03 | 81.47 |
| Intra | 170,049 | 15,154 | 8.91 | 91.09 | mBERT dual-head | 58.34 | 69.63 | 50.20 | 93.61 | 52.96 |
| Intra | 170,049 | 15,154 | 8.91 | 91.09 | mBERT switch-only | 60.46 | 69.23 | 53.66 | 93.75 | N/A |
| Intra | 170,049 | 15,154 | 8.91 | 91.09 | mBERT duration-only | N/A | N/A | N/A | N/A | 52.71 |
| Intra | 170,049 | 15,154 | 8.91 | 91.09 | XLM-R dual-head | 58.71 | 66.79 | 52.37 | 93.43 | 51.46 |
| Tag | 118,906 | 13,206 | 11.11 | 88.89 | mBERT dual-head | 81.34 | 88.40 | 75.33 | 96.16 | 68.49 |
| Tag | 118,906 | 13,206 | 11.11 | 88.89 | mBERT switch-only | 82.63 | 88.32 | 77.63 | 96.38 | N/A |
| Tag | 118,906 | 13,206 | 11.11 | 88.89 | mBERT duration-only | N/A | N/A | N/A | N/A | 68.04 |
| Tag | 118,906 | 13,206 | 11.11 | 88.89 | XLM-R dual-head | 81.66 | 85.79 | 77.92 | 96.11 | 71.36 |

Intra-sentential switches are the hard case for both backbones: dual-head mBERT reaches 58.34% F1 there (recall 50.20%) vs 82.59% for Inter. Switch-only training helps Intra most (+2.12 pp F1). High switch accuracy (≥ 93%) is driven by the non-switch majority: the trivial *never-switch* predictor already scores 94.48 / 91.09 / 88.89% (Inter / Intra / Tag), so the models add only 3.67 / 2.52 / 7.27 pp accuracy (mBERT dual-head). F1 is the informative column. Intra is hard even though its switch rate (8.91%) lies between Inter and Tag, so the difficulty is not class imbalance alone.

![Switch F1 by cs_type and accuracy above the never-switch baseline](figures/fig_cs_type_f1.png)

*Left: switch F1 per cs_type. Right: switch accuracy minus the never-switch accuracy of the same cs_type (pp).*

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

## 8. Qualitative analysis (Chinese / Japanese / Korean – English)

Cases: the six CJK–English cases finalised by the XLM-R owner (3 correct switches, 3 false alarms; picked from the XLM-R baseline's predictions for clear local language boundaries, not randomly sampled), plus `zh:34:s2` as a missed-switch example. mBERT played no part in the selection. English glosses are from the XLM-R case sheet (`xlmr_cases.csv`). The XLM-R probabilities below equal the ones in that sheet, so both reports use the same predictions.

| # | case | pair (record type) | boundary: word t → next word | true switch | P XLM-R | P mBERT | XLM-R | mBERT |
|---|---|---|---|---|---|---|---|---|
| 1 | `zh:7899:s2` @13 | Chinese (Inter) | 努力。 → The | 1 | 0.9912 | 0.9937 | TP (correct switch) | TP (correct switch) |
| 2 | `ja:7524:s1` @19 | Japanese (Intra) | ね, → so | 1 | 0.9975 | 0.9988 | TP (correct switch) | TP (correct switch) |
| 3 | `ko:1051:s1` @6 | Korean (Intra) | 다행이야, → honestly | 1 | 0.9966 | 0.9875 | TP (correct switch) | TP (correct switch) |
| 4 | `zh:1845:s3` @6 | Chinese (Intra) | 照片， → 然后 | 0 | 0.8755 | 0.5225 | FP (false alarm) | FP (false alarm) |
| 5 | `ja:6526:s2` @12 | Japanese (Inter) | た。 → その | 0 | 0.9884 | 0.9902 | FP (false alarm) | FP (false alarm) |
| 6 | `ko:6520:s0` @8 | Korean (Intra) | 예정이다. → 특히 | 0 | 0.9942 | 0.9879 | FP (false alarm) | FP (false alarm) |
| 7 | `zh:34:s2` @6 | Chinese (Tag) | but → 长春 | 1 | 0.0310 | 0.0204 | FN (missed switch) | FN (missed switch) |

Per-word switch probabilities (P = probability that the NEXT word is in the other language; ← t marks the case position):

### Case 1: XLM-R TP (correct switch) / mBERT TP (correct switch) — `zh:7899:s2`, word 13

Visible prefix: `她 很 清楚 制作 一部 成功 的 动画 需要 大量 的 资金 和 努力。` → unseen continuation: `The budget for …`  
Gloss: *She knows that producing a successful animation requires substantial funding and effort.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 她 | zh | 0 | 0.0016 | 0.0002 |
| 1 | 很 | zh | 0 | 0.0104 | 0.0097 |
| 2 | 清楚 | zh | 0 | 0.0210 | 0.0089 |
| 3 | 制作 | zh | 0 | 0.0326 | 0.0109 |
| 4 | 一部 | zh | 0 | 0.0694 | 0.0284 |
| 5 | 成功 | zh | 0 | 0.0105 | 0.0031 |
| 6 | 的 | zh | 0 | 0.0549 | 0.0275 |
| 7 | 动画 | zh | 0 | 0.0112 | 0.0115 |
| 8 | 需要 | zh | 0 | 0.0592 | 0.0543 |
| 9 | 大量 | zh | 0 | 0.0502 | 0.0421 |
| 10 | 的 | zh | 0 | 0.1642 | 0.0523 |
| 11 | 资金 | zh | 0 | 0.0218 | 0.0257 |
| 12 | 和 | zh | 0 | 0.0535 | 0.0200 |
| 13 | 努力。 ← t | zh | 1 | 0.9912 | 0.9937 |
| 14 | The | en | 0 | 0.0003 | 0.0002 |
| 15 | budget | en | 0 | 0.0009 | 0.0002 |
| 16 | for | en | 0 | 0.0009 | 0.0008 |
| 17 | Arcane | en | 0 | 0.0013 | 0.0001 |
| 18 | was | en | 0 | 0.0002 | 0.0002 |
| 19 | incredibly | en | 0 | 0.0002 | 0.0001 |
| 20 | high, | en | 0 | 0.0182 | 0.0041 |
| 21 | about $ | en | 0 | 0.0152 | 0.0056 |
| 22 | 250 | en | 0 | 0.0053 | 0.0008 |
| 23 | million. | en | – |  |  |

### Case 2: XLM-R TP (correct switch) / mBERT TP (correct switch) — `ja:7524:s1`, word 19

Visible prefix: `予防 の 継続 が 大切 だ と わかっ て い て も、 忙しい と つい 忘れ がち だ よ ね,` → unseen continuation: `so maybe we …`  
Gloss: *Even knowing that continued prevention matters, we tend to forget when busy.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 予防 | ja | 0 | 0.0019 | 0.0043 |
| 1 | の | ja | 0 | 0.0045 | 0.0091 |
| 2 | 継続 | ja | 0 | 0.0008 | 0.0015 |
| 3 | が | ja | 0 | 0.0097 | 0.0063 |
| 4 | 大切 | ja | 0 | 0.0009 | 0.0013 |
| 5 | だ | ja | 0 | 0.0003 | 0.0001 |
| 6 | と | ja | 0 | 0.0023 | 0.0008 |
| 7 | わかっ | ja | 0 | 0.0002 | 0.0002 |
| 8 | て | ja | 0 | 0.0028 | 0.0015 |
| 9 | い | ja | 0 | 0.0002 | 0.0005 |
| 10 | て | ja | 0 | 0.0040 | 0.0111 |
| 11 | も、 | ja | 0 | 0.4989 | 0.4259 |
| 12 | 忙しい | ja | 0 | 0.0032 | 0.0022 |
| 13 | と | ja | 0 | 0.0068 | 0.0035 |
| 14 | つい | ja | 0 | 0.0018 | 0.0006 |
| 15 | 忘れ | ja | 0 | 0.0003 | 0.0004 |
| 16 | がち | ja | 0 | 0.0003 | 0.0002 |
| 17 | だ | ja | 0 | 0.0004 | 0.0002 |
| 18 | よ | ja | 0 | 0.0006 | 0.0004 |
| 19 | ね, ← t | ja | 1 | 0.9975 | 0.9988 |
| 20 | so | en | 0 | 0.0021 | 0.0014 |
| 21 | maybe | en | 0 | 0.0295 | 0.0135 |
| 22 | we | en | 0 | 0.0001 | 0.0002 |
| 23 | should | en | 0 | 0.0003 | 0.0004 |
| 24 | develop | en | 0 | 0.0016 | 0.0133 |
| 25 | a | en | 0 | 0.0006 | 0.0012 |
| 26 | better | en | 0 | 0.0006 | 0.0011 |
| 27 | reminder | en | 0 | 0.0112 | 0.0146 |
| 28 | system. | en | – |  |  |

### Case 3: XLM-R TP (correct switch) / mBERT TP (correct switch) — `ko:1051:s1`, word 6

Visible prefix: `미오치치가 갈비뼈가 안 부러졌다고 해서 정말 다행이야,` → unseen continuation: `honestly I was …`  
Gloss: *It is a relief that Miocic did not break his ribs.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 미오치치가 | ko | 0 | 0.0489 | 0.0424 |
| 1 | 갈비뼈가 | ko | 0 | 0.0213 | 0.0047 |
| 2 | 안 | ko | 0 | 0.0016 | 0.0005 |
| 3 | 부러졌다고 | ko | 0 | 0.0012 | 0.0004 |
| 4 | 해서 | ko | 0 | 0.0195 | 0.0049 |
| 5 | 정말 | ko | 0 | 0.0178 | 0.0202 |
| 6 | 다행이야, ← t | ko | 1 | 0.9966 | 0.9875 |
| 7 | honestly | en | 0 | 0.4851 | 0.5744 |
| 8 | I | en | 0 | 0.0002 | 0.0001 |
| 9 | was | en | 0 | 0.0002 | 0.0001 |
| 10 | so | en | 0 | 0.0003 | 0.0004 |
| 11 | worried | en | 0 | 0.0093 | 0.0038 |
| 12 | about | en | 0 | 0.0021 | 0.0020 |
| 13 | him. | en | – |  |  |

### Case 4: XLM-R FP (false alarm) / mBERT FP (false alarm) — `zh:1845:s3`, word 6

Visible prefix: `如果 天气 好 的话， 我会 拍些 照片，` → unseen continuation: `然后 share them …`  
Gloss: *If the weather is good, I will take some photos, then share them with my friends.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 如果 | zh | 0 | 0.0308 | 0.0291 |
| 1 | 天气 | zh | 0 | 0.0021 | 0.0013 |
| 2 | 好 | zh | 0 | 0.0020 | 0.0016 |
| 3 | 的话， | zh | 0 | 0.2723 | 0.1191 |
| 4 | 我会 | zh | 0 | 0.0107 | 0.0334 |
| 5 | 拍些 | zh | 0 | 0.1174 | 0.0660 |
| 6 | 照片， ← t | zh | 0 | 0.8755 | 0.5225 |
| 7 | 然后 | zh | 1 | 0.3246 | 0.2257 |
| 8 | share | en | 0 | 0.5080 | 0.0808 |
| 9 | them | en | 0 | 0.2314 | 0.0582 |
| 10 | with | en | 0 | 0.0337 | 0.0119 |
| 11 | my | en | 0 | 0.0118 | 0.0038 |
| 12 | friends。 | en | – |  |  |

### Case 5: XLM-R FP (false alarm) / mBERT FP (false alarm) — `ja:6526:s2`, word 12

Visible prefix: `多く の 聴衆 が その 意見 に 耳 を 傾け て い た。` → unseen continuation: `その 日 の …`  
Gloss: *Many listeners paid attention to that opinion. The speech that day blended political strategy and personal conviction.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 多く | ja | 0 | 0.0015 | 0.0006 |
| 1 | の | ja | 0 | 0.0084 | 0.0122 |
| 2 | 聴衆 | ja | 0 | 0.0018 | 0.0005 |
| 3 | が | ja | 0 | 0.0143 | 0.0355 |
| 4 | その | ja | 0 | 0.0168 | 0.0178 |
| 5 | 意見 | ja | 0 | 0.0009 | 0.0001 |
| 6 | に | ja | 0 | 0.0050 | 0.0013 |
| 7 | 耳 | ja | 0 | 0.0007 | 0.0002 |
| 8 | を | ja | 0 | 0.0025 | 0.0005 |
| 9 | 傾け | ja | 0 | 0.0003 | 0.0001 |
| 10 | て | ja | 0 | 0.0024 | 0.0022 |
| 11 | い | ja | 0 | 0.0001 | 0.0003 |
| 12 | た。 ← t | ja | 0 | 0.9884 | 0.9902 |
| 13 | その | ja | 0 | 0.2160 | 0.2430 |
| 14 | 日 | ja | 0 | 0.0794 | 0.2299 |
| 15 | の | ja | 0 | 0.2068 | 0.1367 |
| 16 | スピーチ | ja | 0 | 0.0230 | 0.0607 |
| 17 | は、 | ja | 1 | 0.4935 | 0.5635 |
| 18 | political | en | 0 | 0.0685 | 0.0027 |
| 19 | strategy | en | 0 | 0.8132 | 0.8446 |
| 20 | and | en | 0 | 0.0310 | 0.0015 |
| 21 | personal | en | 0 | 0.0780 | 0.0002 |
| 22 | conviction | en | 0 | 0.7672 | 0.6273 |
| 23 | seemed | en | 0 | 0.0057 | 0.0008 |
| 24 | to | en | 0 | 0.0029 | 0.0005 |
| 25 | blend | en | 0 | 0.0122 | 0.0016 |
| 26 | together | en | 0 | 0.0415 | 0.0397 |
| 27 | seamlessly. | en | – |  |  |

### Case 6: XLM-R FP (false alarm) / mBERT FP (false alarm) — `ko:6520:s0`, word 8

Visible prefix: `여자 선수들은 경기력 향상을 위해 훈련 계획을 조정할 예정이다.` → unseen continuation: `특히 팀 미팅에서는 …`  
Gloss: *The female athletes will adjust their training plans to improve performance.*

| idx | word | lang | true switch next | P XLM-R | P mBERT |
|---|---|---|---|---|---|
| 0 | 여자 | ko | 0 | 0.0037 | 0.0071 |
| 1 | 선수들은 | ko | 0 | 0.0349 | 0.0276 |
| 2 | 경기력 | ko | 0 | 0.0019 | 0.0009 |
| 3 | 향상을 | ko | 0 | 0.0011 | 0.0008 |
| 4 | 위해 | ko | 0 | 0.0348 | 0.0282 |
| 5 | 훈련 | ko | 0 | 0.0012 | 0.0013 |
| 6 | 계획을 | ko | 0 | 0.0010 | 0.0014 |
| 7 | 조정할 | ko | 0 | 0.0005 | 0.0002 |
| 8 | 예정이다. ← t | ko | 0 | 0.9942 | 0.9879 |
| 9 | 특히 | ko | 0 | 0.6591 | 0.6914 |
| 10 | 팀 | ko | 0 | 0.0098 | 0.0217 |
| 11 | 미팅에서는 | ko | 1 | 0.3763 | 0.2062 |
| 12 | injury | en | 0 | 0.4274 | 0.4472 |
| 13 | prevention | en | 0 | 0.8568 | 0.8347 |
| 14 | strategies | en | 1 | 0.9368 | 0.9560 |
| 15 | 를 | ko | 0 | 0.0084 | 0.0105 |
| 16 | 강조할 | ko | 0 | 0.0017 | 0.0004 |
| 17 | 것이다. | ko | – |  |  |

### Case 7: XLM-R FN (missed switch) / mBERT FN (missed switch) — `zh:34:s2`, word 6

Visible prefix: `武汉三镇 的 防守 也 很 强， but` → unseen continuation: `长春 still managed …`  
Gloss: *Wuhan Three Towns' defence was also strong, but Changchun still managed to score.*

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

**False alarms, quantified (all 12 pairs, all test positions).** Punctuation is the last character of word t (the last visible word) after stripping closing quotes/brackets: sentence-final = `!.?؟।…。！？`, clause = `,:;،、，：；`. The base-rate columns give the same shares over all non-switch positions, i.e. how common the context is anyway.

| model | false alarms | after sentence-final punct. | after clause punct. | after either | no punctuation | P ≥ 0.9 | base rate: sentence-final / clause |
|---|---|---|---|---|---|---|---|
| XLM-R dual-head | 7,282 | 7.99% | 62.22% | 70.21% | 29.79% | 8.50% | 0.27% / 3.66% |
| mBERT dual-head | 5,981 | 7.89% | 61.18% | 69.07% | 30.93% | 9.66% | 0.27% / 3.66% |
| mBERT switch-only | 6,400 | 6.70% | 56.64% | 63.34% | 36.66% | 15.77% | 0.27% / 3.66% |

False-alarm rate by context (share of non-switch positions predicted as switch):

| model | after sentence-final punct. | after clause punct. | no punctuation |
|---|---|---|---|
| XLM-R dual-head | 47.98% | 27.99% | 0.51% |
| mBERT dual-head | 38.91% | 22.60% | 0.44% |
| mBERT switch-only | 35.37% | 22.39% | 0.55% |

Per pair, dual-head models (share of the pair's false alarms after any punctuation / with P ≥ 0.9):

| pair | XLM-R false alarms | XLM-R after punct. | XLM-R P ≥ 0.9 | mBERT false alarms | mBERT after punct. | mBERT P ≥ 0.9 |
|---|---|---|---|---|---|---|
| Arabic-English | 469 | 59.91% | 11.94% | 432 | 55.56% | 12.04% |
| Chinese-English | 930 | 83.66% | 4.52% | 602 | 77.24% | 6.81% |
| French-English | 447 | 89.93% | 15.21% | 415 | 90.60% | 16.63% |
| German-English | 553 | 88.43% | 4.16% | 492 | 87.40% | 4.88% |
| Hindi-English | 756 | 18.65% | 11.77% | 584 | 21.75% | 10.96% |
| Italian-English | 446 | 89.46% | 13.00% | 388 | 89.43% | 12.37% |
| Japanese-English | 490 | 56.94% | 14.90% | 399 | 55.14% | 19.55% |
| Korean-English | 461 | 63.34% | 11.71% | 421 | 62.47% | 13.78% |
| Malay-English | 759 | 75.49% | 5.67% | 669 | 74.74% | 5.23% |
| Philippines-English | 753 | 70.52% | 3.45% | 533 | 65.29% | 4.32% |
| Russian-English | 723 | 71.78% | 1.80% | 584 | 72.26% | 3.08% |
| Spanish-English | 495 | 86.67% | 14.95% | 462 | 85.06% | 14.72% |

Punctuation is where false alarms concentrate: 70.21% of XLM-R's and 69.07% of mBERT's false alarms follow punctuation, although only 3.93% of non-switch positions do. Most of these are clause punctuation (61.18% for mBERT), not sentence-final (7.89%), because commas are far more frequent; per occurrence, sentence-final punctuation is riskier: a non-switch word ending in `。.!?` becomes a false alarm 38.91% of the time for mBERT (47.98% XLM-R), vs 0.44% without punctuation. Most false alarms are not confident: only 8.50% (XLM-R) and 9.66% (mBERT) have P ≥ 0.9, so high-confidence false alarms like cases 5–6 are the minority. The pattern holds in every pair except Hindi (21.75%), where most false alarms (mBERT) occur without punctuation.

**Do the two models fail in the same place?** Error overlap of the dual-head models over **all** test positions of every pair, false alarms and misses counted separately (share = fraction of one model's errors that the other model also makes):

| pair | FA XLM-R | FA mBERT | FA both | FA: % of XLM-R | FA: % of mBERT | miss XLM-R | miss mBERT | miss both | miss: % of XLM-R | miss: % of mBERT |
|---|---|---|---|---|---|---|---|---|---|---|
| Arabic-English | 469 | 432 | 338 | 72.07% | 78.24% | 959 | 973 | 872 | 90.93% | 89.62% |
| Chinese-English | 930 | 602 | 517 | 55.59% | 85.88% | 1,289 | 1,411 | 1,137 | 88.21% | 80.58% |
| French-English | 447 | 415 | 371 | 83.00% | 89.40% | 494 | 510 | 462 | 93.52% | 90.59% |
| German-English | 553 | 492 | 430 | 77.76% | 87.40% | 340 | 391 | 309 | 90.88% | 79.03% |
| Hindi-English | 756 | 584 | 482 | 63.76% | 82.53% | 971 | 1,089 | 905 | 93.20% | 83.10% |
| Italian-English | 446 | 388 | 358 | 80.27% | 92.27% | 572 | 608 | 536 | 93.71% | 88.16% |
| Japanese-English | 490 | 399 | 321 | 65.51% | 80.45% | 925 | 966 | 861 | 93.08% | 89.13% |
| Korean-English | 461 | 421 | 360 | 78.09% | 85.51% | 677 | 683 | 618 | 91.29% | 90.48% |
| Malay-English | 759 | 669 | 557 | 73.39% | 83.26% | 1,444 | 1,518 | 1,351 | 93.56% | 89.00% |
| Philippines-English | 753 | 533 | 406 | 53.92% | 76.17% | 2,745 | 2,874 | 2,625 | 95.63% | 91.34% |
| Russian-English | 723 | 584 | 483 | 66.80% | 82.71% | 1,187 | 1,262 | 1,105 | 93.09% | 87.56% |
| Spanish-English | 495 | 462 | 405 | 81.82% | 87.66% | 694 | 711 | 642 | 92.51% | 90.30% |
| all 12 pairs | 7,282 | 5,981 | 5,028 | 69.05% | 84.07% | 12,297 | 12,996 | 11,423 | 92.89% | 87.90% |

**Misses are shared almost completely, false alarms much less.** 92.89% of XLM-R's missed switches are also missed by mBERT (87.90% the other way), so the switches neither backbone can anticipate are the same ones. For false alarms the overlap is 69.05% / 84.07%, lowest in Philippines (53.92%), Chinese (55.59%), Hindi (63.76%): XLM-R fires on more positions (7,282 vs 5,981 false alarms) and mBERT's are mostly a subset of them, matching mBERT's higher precision / lower recall.

Within the cases, mBERT reaches the same outcome as XLM-R on 7 of 7. They illustrate the pattern above: a switch predicted at punctuation is right when the next sentence starts in English (cases 1–3) and a false alarm when English only begins a few words later (case 4: 照片， → 然后 → share; case 5: た。 → その日のスピーチは、 → political …; case 6: 예정이다. → 특히 … → injury prevention): the models anticipate a switch but cannot place it exactly. Without a punctuation cue (case 7: 强， → but → 长春), short intra-sentence insertions get near-zero probability from both. mBERT is less sure on case 4 (0.52 vs 0.88), consistent with its higher precision and lower recall. Cases are illustrative, not a random sample; labels are silver.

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
python demo.py --run ../runs/kaggle_weights/runs/mbert_multi --device cpu --delay 0.4 --id zh:4329:s0   # test sentence + true answers
python demo.py --run ../runs/kaggle_weights/runs/mbert_multi --device cpu --text "我今天下午有一个 meeting，然后 we can grab lunch"   # any text
```

CPU speed (MacBook Air M2, fanless, fp32, prefix re-encoded at every word, no KV cache): **≈ 33–39 ms per word** when run back-to-back on 15–20-word sentences, 45 ms/word mean on a 120-word input, up to ~70 ms/word when the words are paced with `--delay`. Model loading takes a few seconds.

With `--id`, the demo streams a test sentence and adds the **true answer** (does the next word really switch, and the true duration bin) and a result column (correct / MISSED / FALSE ALARM). The last word has no next word, so it is shown as `(end of text)` instead of a switch prediction. The demo uses three test sentences: two correct sentence-boundary switches (`zh:4329:s0` 吗？ → so interesting!, switch right but duration bin wrong; `zh:7899:s2` 努力。 → The budget …, switch and duration right) and one sentence whose three intra-sentence switches are all missed (`zh:34:s2` 强， → but → 长春 → still …). Outputs are in `results/phase2/final/demo_outputs.txt`; a 25-second replay video of a real CPU run is `results/phase2/final/demo_cpu.mp4` (rendered from the recorded output with the original per-word timing, not a screen capture; only the model-loading wait is shortened).

## 10. Limitations

- **One seed (6130) per model.** Bootstrap intervals cover test sampling only, not training variance; the small duration gain of multitask and the mBERT–XLM-R F1 gap could change with another seed.
- **Silver labels.** Word languages come from automatic script / word-frequency rules; no manual audit of label accuracy. Errors at language-ambiguous words (names, numbers, loanwords) count against the model.
- **cs_type is record-level**, inherited from the source record, not an event-level label of each switch; the by-type tables compare record groups, not switch types.
- **No decoder model.** The planned Qwen2.5-3B (decoder-only) comparison was not run, so the report compares two encoder backbones made causal with a mask, not encoder vs decoder paradigms.
- SwitchLingua is a synthetic (LLM-generated) dataset; no claim is made about real conversational speech or text.
- XLM-R switch-only summary numbers (confirmed by the XLM-R owner) are taken from their report, not recomputed here.

## Files

`results/phase2/final/`: `performance_mbert_{dual_head,switch_only,duration_only}.json` (team format; field names and order identical to the XLM-R `performance_json/`), `metrics_all.json` (every number above, unrounded), `per_pair_f1.csv`, `bootstrap_*.json`, `qualitative.{json,md}`, `error_stats.json`, `nopeek_real.json`, `demo_outputs.txt`, `demo_cpu.mp4`, `figures/`. Predictions: `results/phase2/mbert/preds_{val,test}.csv.gz`, `results/phase2/single_task/*/preds_*.csv.gz`.
