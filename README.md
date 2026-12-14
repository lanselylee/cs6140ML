# Predictive Multitask Learning for Streaming Code-Switching

**CS6140 Machine Learning, Group 5** · Hao Chen, Maojin Zhao, Xiaomeng Li, Zhaoyu Li · Northeastern University

Can a model see a language switch coming before it happens? In a streaming setting, a model reads a code-switched text one word at a time. After word *t* it sees only the prefix *w*<sub>1</sub> … *w*<sub>t</sub> and predicts two things:

1. **Switch:** will word *t*+1 be in the other language?
2. **Duration:** if it switches, how long will the new-language run be: 1–2, 3–6 or 7+ words?

We make two multilingual encoders, **XLM-R-base** and **mBERT-base**, strictly causal, add a switch head and a duration head on top, and train both on the same word-level benchmark built from 12 X–English pairs of SwitchLingua.

---

## Key results

Test split, 481,277 scored word positions, scores in %. "Mean" and σ are taken over the 12 per-pair F1 scores; σ is the population standard deviation (σ<sub>universality</sub>). Switch threshold is fixed at 0.5 and was not tuned.

| Model | Anticipatory F1 | Duration acc. | Mean pair F1 | σ |
|---|---:|---:|---:|---:|
| Always-No-Switch | 0.00 | – | 0.00 | 0.00 |
| Current-word count baseline (tuned) | 54.32 | 39.47 | 54.91 | 8.19 |
| **XLM-R dual-head** | 73.15 | **66.38** | 73.40 | 10.15 |
| **mBERT dual-head** | 73.25 | 65.94 | 73.31 | 10.62 |
| XLM-R switch-only | 74.34 | – | 74.57 | 9.86 |
| mBERT switch-only | **74.53** | – | **74.77** | **9.44** |
| XLM-R duration-only | – | 66.11 | – | – |
| mBERT duration-only | – | 65.59 | – | – |

Main findings:

- **The two backbones tie.** The F1 gap is +0.09 for mBERT, with a 95% paired-bootstrap CI of [−0.11, +0.31]. Both beat the best current-word baseline by about 19 points.
- **Multitask learning has a mild negative transfer.** Training both heads together raises duration accuracy only slightly (+0.30 for XLM-R, +0.34 for mBERT), while switch F1 drops by 1.19 and 1.26. For mBERT the drop is significant (CI [+1.04, +1.46]).
- **Universality.** We compare σ only among models whose F1 beats the strongest baseline, because a model that never predicts a switch has σ = 0. Under this rule:
  - among dual-head models, XLM-R is more uniform (σ gap +0.47, CI [+0.21, +0.73]);
  - switch-only training has the lowest σ and the highest mean F1 of all trained models.
- **Language pairs.** Korean–English is the easiest pair and Philippines–English the hardest. Without Philippines, σ falls from about 10 to about 6.
- **Errors.**
  - About 70% of false alarms come right after punctuation, and many fire only one word early.
  - Switches inside a sentence are much harder than switches between sentences: F1 ≈ 58 vs. ≈ 82.
- **No peeking.** On 1,200 real test windows, replacing every sub-word after word *t* changed the trained mBERT's earlier predictions by exactly 0.

---

## Repository layout

```
streaming/                  causal dual-head pipeline (training, prediction, analysis, demo)
  model.py                  CausalDualHead: encoder with is_decoder=True + switch head + duration head
  data.py                   window loading, padding, length-bucketed batches
  encode_model.py           encode the shared word-level labels for another tokenizer (mBERT)
  train.py                  training loop (dual-head or --task switch | duration)
  predict.py                per-word prediction CSV, scored with the group's cs_eval.py
  run_all.sh                train one dual-head model, then predict and score val + test
  run_single_task.sh        train one single-task control, then predict and score
  final_report.py           every metric from the saved predictions + Performance JSONs
  bootstrap_ci.py           paired record-level bootstrap confidence intervals
  single_task_compare.py    single-task controls vs. multitask
  compare_plots.py          XLM-R vs. mBERT comparison table and figures
  final_figures.py          final figures (per-pair F1, single-task, loss curves)
  error_stats.py            false-alarm profile, XLM-R/mBERT error overlap, cs_type breakdown
  qualitative.py            per-word probabilities for selected Chinese–English cases
  demo.py                   command-line streaming demo
  web_demo.py               browser streaming demo (http://localhost:8765)
  render_demo_video.py      records demo.py runs as a backup MP4
  tests/test_causal.py      unit no-peek test (small random XLM-R and mBERT models)
  tests/test_nopeek_real.py no-peek test with the trained checkpoint on real test windows
xlmr/                       XLM-R implementation, experiments and results (see xlmr/README.md)
  model.py, word_data.py, train.py, single_task.py
  lid_features.py, lid_model.py, train_lid.py      online language-ID variant
  run_short_experiments.py                         current-word baseline and threshold experiments
  performance_xlmr_*.json                          5 Performance JSONs
  results_*.csv, figure_*.png                      tables and figures
kaggle/
  train_mbert.ipynb                    mBERT dual-head training on a Kaggle GPU
  single_task/                         mBERT single-task controls (switch-only, duration-only, multitask rerun)
results/phase2/
  mbert/                    mBERT dual-head: logs, val/test predictions, cs_eval output
  xlmr_baseline/            XLM-R dual-head: logs, test predictions, training config
  single_task/              mBERT single-task controls and comparison
  figures/                  XLM-R vs. mBERT comparison (Update 2)
  final/                    final metrics, mBERT Performance JSONs, bootstrap CIs,
                            error statistics, no-peek result, qualitative cases, figures
```

---

## Data

**Source.** We use the text part of [SwitchLingua](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text) (Xie et al., 2025), restricted to 12 X–English pairs:

| Own script (switch visible in the characters) | Latin script (shared alphabet with English) |
|---|---|
| Arabic, Chinese, Japanese, Korean, Russian, Hindi | French, German, Italian, Spanish, Malay, Filipino (dataset name: Philippines) |

Cantonese–English, German–French (which has no English side) and Vietnamese–English are not part of this common setting.

**Shared Phase 1 package** (`Shared_Phase1_Common12_v4`). Both models train and are scored on the same package. It holds `labels/`, `encoded/` and the group's `code/` folder, which contains `prepare.py` and `vendor/cs_eval.py`. Its preprocessing steps are:

- **Split.** Records are split once, about 80/10/10. Any text that appears in more than one split is removed, so no test sentence is seen in training.
- **Words.** jieba segments Chinese and fugashi segments Japanese; a shared Unicode-aware tokenizer handles the rest. Punctuation stays attached to the preceding word.
- **Silver language tags.** There are no gold word-level tags.
  - Six pairs are tagged by script.
  - The Latin-script pairs combine a language detector (lingua), word frequencies (wordfreq) and Viterbi smoothing.
- **Labels.** For every word *t*:
  - y<sup>sw</sup> = 1 if word *t*+1 is in the other language, else 0.
  - y<sup>dur</sup> is the length bin of the new run (1–2 / 3–6 / 7+); it is −1 (ignored) where there is no switch.
- **Sub-words.** Each word's labels sit on its last sub-word; every other sub-word gets −1. Both tokenizers are therefore scored on the identical word positions.
- **Streaming windows.** Texts are cut on word boundaries into overlapping windows of at most 256 sub-words. Repeated context is masked, so each word is scored exactly once.

| | Train | Val | Test |
|---|---:|---:|---:|
| Records | 74,304 | 9,257 | 9,307 |
| Scored word positions | 3,850,758 | 478,427 | 481,277 |

The test split has 38,972 true switches (8.1%). Their duration bins are 1–2 / 3–6 / 7+ words = 36.7 / 23.8 / 39.5%.

**Licence.** SwitchLingua's licence does not allow redistributing its text. The dataset and the Phase 1 package are not in this repository: download SwitchLingua from Hugging Face, and get the Phase 1 package from the team.

---

## Method

- **Causal encoder.** `config.is_decoder=True` turns on the Transformer decoder's look-ahead mask, so sub-word *i* attends only to sub-words ≤ *i*. The prediction for word *t* is read from the hidden state of its last sub-word.
- **Two heads, one encoder.** A switch head (768 → 2) and a duration head (768 → 3) share the encoder.
- **Loss.** L = λ<sub>1</sub> CE(switch) + λ<sub>2</sub> CE(duration), with λ<sub>1</sub> = λ<sub>2</sub> = 1 and `ignore_index=-1`, so the duration loss counts only at true switches.
- **One recipe for every model:**
  - AdamW, learning rate 2e-5, weight decay 0.01
  - micro-batch 4 × accumulation 4, 3% linear warm-up, then linear decay
  - 3 epochs (43,380 updates), fp16, seed 6130
- **Checkpoint selection.** On validation only, every 10,000 updates and at each epoch end, by the mean of switch F1 and duration macro-F1. Test is predicted once.
- **Controls and variants:**
  - switch-only and duration-only models, where the other head is frozen and left out of the loss
  - for XLM-R also: λ<sub>2</sub> = 0.5; an online language-ID input estimated from the prefix only; post-hoc validation-tuned thresholds
- **Metrics.** Main metrics come from the group's unmodified `cs_eval.py`: Anticipatory F1 (switch class), Duration Accuracy at true switches, and macro-average accuracy over record types. Per-pair F1 and σ<sub>universality</sub> are reported, with paired bootstrap CIs over the 9,307 test records (2,000 resamples).

XLM-R was trained on one RTX 3080, and mBERT on a Kaggle T4 (about 2 h 53 min per model).

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r streaming/requirements.txt
```

Put the shared Phase 1 package at `data/Shared_Phase1_Common12_v4/`. The `.gitignore` keeps data, runs and checkpoints out of git.

---

## Reproducing the results

### 1. Training (GPU)

```bash
# encode the labels for mBERT's tokenizer (once)
python streaming/encode_model.py --data_root data/Shared_Phase1_Common12_v4 --model mbert

# mBERT dual-head: trains, then predicts and scores val and test
bash streaming/run_all.sh data/Shared_Phase1_Common12_v4 runs mbert

# mBERT single-task controls and the matched multitask rerun
for T in switch duration multi; do
  bash streaming/run_single_task.sh data/Shared_Phase1_Common12_v4 runs $T
done
```

On Kaggle, use `kaggle/train_mbert.ipynb` (one GPU) or `kaggle/single_task/train_mbert_single_task.ipynb` (two T4s). Both need Internet on and the Phase 1 package attached as a dataset.

The XLM-R code in `xlmr/` is a snapshot of the original experiment workspace and expects its directory layout. See `xlmr/README.md`.

### 2. Every number, table and figure (CPU, from the committed predictions)

```bash
python streaming/final_report.py --data_root data/Shared_Phase1_Common12_v4
python streaming/bootstrap_ci.py \
    --xlmr_preds results/phase2/xlmr_baseline/test_predictions.csv.gz \
    --mbert_preds results/phase2/mbert/preds_test.csv.gz \
    --json results/phase2/final/bootstrap_xlmr_vs_mbert_dual.json
python streaming/bootstrap_ci.py \
    --xlmr_preds results/phase2/single_task/mbert_multi/preds_test_switch.csv.gz \
    --mbert_preds results/phase2/single_task/mbert_switch/preds_test_switch.csv.gz \
    --a_name "mBERT multitask(sw-sel)" --b_name "mBERT switch-only" \
    --json results/phase2/final/bootstrap_mbert_switchonly_vs_multitask.json
python streaming/final_figures.py
python streaming/error_stats.py
```

`final_report.py` asserts two things: that its numbers match `cs_eval.py`, and that the `(id, word_idx)` positions and labels of the mBERT and XLM-R predictions are identical (481,277 test positions, 38,972 true switches).

### 3. Leak checks

```bash
# unit test: small random XLM-R and mBERT models; a bidirectional control must fail
python streaming/tests/test_causal.py

# trained checkpoint on real test windows (needs best.pt)
python streaming/tests/test_nopeek_real.py --run RUN \
    --data_root data/Shared_Phase1_Common12_v4 --n 1200 \
    --out results/phase2/final/nopeek_real.json
```

`RUN` is a training output folder that holds `best.pt` and `meta.json`. The checkpoints (about 700 MB each) are not committed; the mBERT ones are kept in the team's Kaggle kernel output (`runs/mbert_multi`).

---

## Streaming demo

Both demos run the trained mBERT on a laptop CPU. At every word the model gets only the prefix, and the prediction is read at the last sub-word, exactly as in training. Test sentences are loaded at run time from the local Phase 1 labels by id, so no dataset text is stored in the code.

```bash
# browser demo, then open http://localhost:8765
python streaming/web_demo.py --run RUN --device cpu

# command line
python streaming/demo.py --run RUN --text "我今天下午有一个 meeting，然后 we can grab lunch together." --delay 0.4
python streaming/demo.py --run RUN --id zh:1845:s3 --delay 0.4    # a test sentence with its true answers
```

The browser demo has three preset test sentences:

- **Correct switch:** `zh:7899:s2`
- **False alarm:** `zh:1845:s3`, which fires after a comma one word before the real switch
- **Missed switch:** `zh:34:s2`

You can also type your own sentence. The first run downloads `bert-base-multilingual-cased`.

---

## Result files

| File | Content |
|---|---|
| `results/phase2/final/performance_mbert_{dual_head,switch_only,duration_only}.json` | mBERT Performance JSONs |
| `xlmr/performance_xlmr_{dual_head,switch_only,duration_only,lambda_dur_0.5,online_lid}.json` | XLM-R Performance JSONs |
| `results/phase2/final/metrics_all.json`, `per_pair_f1.csv` | all mBERT metrics, per-pair F1 for every model |
| `xlmr/results_final_summary.csv`, `results_per_pair_f1.csv`, `results_universality.csv` | XLM-R summary, per-pair F1, σ |
| `results/phase2/final/bootstrap_*.json` | paired bootstrap CIs |
| `results/phase2/final/error_stats.json` | false-alarm profile, error overlap, cs_type breakdown |
| `results/phase2/final/nopeek_real.json` | no-peek test on real data |
| `results/phase2/single_task/single_task_comparison.md` | single-task controls vs. multitask |
| `results/phase2/final/figures/`, `results/phase2/figures/`, `xlmr/figure_*.png` | figures |

In the Performance JSONs, fractions are unrounded, and tasks a model was not trained on are `null`.

---

## Reference

Xie, P., Liu, X., Bie, Y., Chan, T. W., Song, Y., Wang, Y., Chen, H., and Chen, K. 2025. *SwitchLingua: The First Large-Scale Multilingual and Multi-Ethnic Code-Switching Dataset.* In Advances in Neural Information Processing Systems 38 (NeurIPS 2025), pp. 56182–56211. [doi:10.52202/085713-1683](https://doi.org/10.52202/085713-1683)
