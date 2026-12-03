# mBERT single-task controls vs multitask (test, 481,277 positions, threshold 0.5)

Each model starts from pretrained `bert-base-multilingual-cased`, same data / split / hyper-parameters / 3-epoch budget / seed 6130. Inactive head frozen and out of the loss. Checkpoints chosen on validation only. Single seed: differences are not significance tests.

## Switch prediction

| Model | sel. step | val F1 | test F1 | P | R | FP | FN | pair mean | σ |
|---|---|---|---|---|---|---|---|---|---|
| switch-only | 40000 | 74.63 | 74.53 | 80.81 | 69.15 | 6,400 | 12,023 | 74.77 | 9.44 |
| multitask (switch-selected) | 43380 | 73.52 | 73.26 | 81.29 | 66.68 | 5,980 | 12,986 | 73.34 | 10.55 |
| duration-only | 40000 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| multitask (duration-selected) | 40000 | 73.48 | 73.25 | 81.28 | 66.65 | 5,981 | 12,996 | 73.31 | 10.62 |
| multitask rerun (joint-selected) | 40000 | 73.48 | 73.25 | 81.28 | 66.65 | 5,981 | 12,996 | 73.31 | 10.62 |
| multitask reported baseline (joint-selected) | 40000 | 73.48 | 73.25 | 81.28 | 66.65 | 5,981 | 12,996 | 73.31 | 10.62 |

## Duration prediction (at all true switches, independent of switch predictions)

| Model | sel. step | val mF1 | test acc | test macro-F1 | F1 1-2 | F1 3-6 | F1 7+ |
|---|---|---|---|---|---|---|---|
| switch-only | 40000 | N/A | N/A | N/A | N/A | N/A | N/A |
| multitask (switch-selected) | 43380 | 61.70 | 65.97 | 61.81 | 71.98 | 39.88 | 73.57 |
| duration-only | 40000 | 61.69 | 65.59 | 61.62 | 71.26 | 40.09 | 73.49 |
| multitask (duration-selected) | 40000 | 62.01 | 65.94 | 62.11 | 71.89 | 40.91 | 73.53 |
| multitask rerun (joint-selected) | 40000 | 62.01 | 65.94 | 62.11 | 71.89 | 40.91 | 73.53 |
| multitask reported baseline (joint-selected) | 40000 | 62.01 | 65.94 | 62.11 | 71.89 | 40.91 | 73.53 |

## Matched comparisons (multitask minus single-task, percentage points)

- Switch F1: -1.26 pp (multitask 73.26 vs switch-only 74.53)
- Duration accuracy: +0.34 pp; duration macro-F1: +0.49 pp

## Per-pair switch F1

| Pair | switch-only | multitask (switch-sel.) | Δ |
|---|---|---|---|
| Arabic-English | 75.90 | 74.92 | -0.98 |
| Chinese-English | 73.93 | 72.61 | -1.32 |
| French-English | 83.29 | 82.88 | -0.41 |
| German-English | 80.01 | 78.42 | -1.59 |
| Hindi-English | 72.65 | 70.29 | -2.36 |
| Italian-English | 81.17 | 80.20 | -0.98 |
| Japanese-English | 80.78 | 80.13 | -0.65 |
| Korean-English | 85.25 | 85.17 | -0.08 |
| Malay-English | 66.75 | 64.86 | -1.89 |
| Philippines-English | 49.18 | 44.56 | -4.61 |
| Russian-English | 68.85 | 66.99 | -1.86 |
| Spanish-English | 79.45 | 79.05 | -0.39 |

## Per-pair duration (accuracy / macro-F1)

| Pair | n switches | duration-only | multitask (dur.-sel.) |
|---|---|---|---|
| Arabic-English | 3,095 | 61.94 / 59.38 | 61.94 / 59.35 |
| Chinese-English | 4,057 | 66.63 / 60.63 | 66.23 / 60.31 |
| French-English | 2,748 | 66.23 / 61.17 | 66.34 / 61.39 |
| German-English | 1,995 | 67.72 / 61.91 | 67.77 / 62.33 |
| Hindi-English | 3,061 | 68.31 / 59.78 | 68.87 / 59.98 |
| Italian-English | 2,635 | 64.90 / 59.87 | 65.65 / 60.90 |
| Japanese-English | 3,748 | 78.12 / 63.10 | 78.18 / 64.41 |
| Korean-English | 3,825 | 70.80 / 66.31 | 71.22 / 66.97 |
| Malay-English | 3,539 | 60.44 / 59.10 | 61.66 / 60.34 |
| Philippines-English | 4,226 | 53.53 / 53.02 | 54.21 / 53.80 |
| Russian-English | 3,133 | 63.84 / 61.68 | 64.41 / 62.42 |
| Spanish-English | 2,910 | 66.46 / 62.69 | 66.49 / 62.76 |

## Duration confusion matrices (rows = true 1-2 / 3-6 / 7+, cols = predicted)

- duration-only: [[10727, 2019, 1556], [3062, 3292, 2935], [2015, 1822, 11544]]
- multitask (duration-selected): [[10824, 1986, 1492], [3030, 3401, 2858], [1957, 1952, 11472]]

## Notes

- Reproducibility: the multitask rerun on Kaggle produced a validation log identical to the original mBERT run and byte-identical test predictions at step 40,000, so the reported baseline (joint-selected, step 40,000) is also the duration-matched comparator. Only the switch-matched comparator (step 43,380) is new.
- Same direction as the teammate's XLM-R controls: switch-only beats multitask on switch F1 (XLM-R +1.19 pp, mBERT +1.26 pp); multitask is slightly better on duration (XLM-R accuracy +0.30 / macro-F1 +0.24 pp; mBERT +0.34 / +0.49 pp).
- Switch-only wins on all 12 pairs and has lower σ (9.44 vs 10.55); the largest gain is Philippines-English (+4.61 pp).
- One seed, no significance test: the duration gain is small (about 130 more correct of 38,972 switches).

Files: `mbert_{switch,duration,multi}/` = meta.json (selected steps per rule), val_log.csv, train_log.csv (loss curves), val_pairs.jsonl, eval logs, gzipped test predictions keyed by (id, word_idx). The multitask joint/duration-selected predictions equal `../mbert/preds_test.csv.gz`. `single_task_metrics.json` holds every number above.
