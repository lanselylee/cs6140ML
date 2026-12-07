# XLM-R Code-Switch Prediction

This directory contains our XLM-R-base implementation and experiments for the CS6140 project.

Given a bilingual prefix, the model predicts:
1. Whether the next word switches language.
2. The length of the upcoming language segment: 1–2, 3–6, or 7+ words.

## Model and Data

- Causal attention restricts each prediction to the visible prefix.
- A shared backbone supports switch and duration classification heads.
- Experiments use the shared 12-language-pair v4 dataset with an approximately 80/10/10 train/validation/test split.
- Supervision and evaluation use shared word-level positions. Task labels are placed on the final subword of each word.
- Duration loss is computed only at true switch positions.

## Files

| File | Purpose |
| --- | --- |
| model.py | Causal XLM-R backbone, dual heads, and multitask loss |
| word_data.py | Dataset loading, batching, and integrity checks |
| train.py | Multitask training with configurable duration loss weight |
| evaluate_common12_baseline.py | Prediction export |
| score_common12_baseline.py | Shared evaluation and additional metrics |
| run_short_experiments.py | Current-word baseline and threshold experiments |
| lid_features.py | Causal estimation of prefix language IDs |
| lid_model.py | XLM-R with language-ID embeddings |
| train_lid.py | Language-ID experiment training |
| single_task.py | Switch-only and duration-only controls |
| check_word_phase2.py | Baseline implementation checks |
| check_lid.py | Language-ID implementation checks |
| check_single_task.py | Single-task implementation checks |

## Experimental Setup

Models are trained from pretrained XLM-R-base weights for three epochs. Checkpoints and decision thresholds are selected using validation data, not test data.

Experiments include loss-weight adjustment, threshold tuning, prefix language-ID features, and single-task controls.

## Reproducibility Notes

These files are snapshots of the experiment code and currently depend on the original project directory structure, validated dataset files, and preflight artifacts. They are not yet a standalone installation package.

Training data, model checkpoints, and full prediction files are not included in this directory. Language labels are automatically generated silver references.


## Final results and analysis

The final artifacts are stored alongside the existing training code in this directory.

- [Integrated final report PDF](XLMR_Final_Report.pdf) and [self-contained HTML](XLMR_Final_Report.html).
- `performance_xlmr_*.json`: five standardized performance files with unrounded fractions; untrained tasks are null.
- `results_final_summary.csv`: all experiment configurations and baselines.
- `results_per_pair_f1.csv`, `results_universality.csv`, `results_sigma_sensitivity.csv`: per-pair performance and population standard deviations.
- `results_burstiness.csv`, `results_per_type.csv`: duration controls and record-type breakdowns.
- `figure_*.png`: model, convergence and performance figures.
- `qualitative_cases.csv`, `qualitative_case_ids.txt`, `qualitative_case_*.png`: six CJK-English case positions, probabilities and illustrative plots. Case selection was purposive, not an estimate of population error frequencies. Source language labels are silver; translation drafts require presenter confirmation.

The standard dual-head baseline scores 73.15% switch F1 and 66.38% conditional duration accuracy. Switch-only scores 74.34% F1. In the task-matched duration comparison, multitask scores 66.41% accuracy versus duration-only at 66.11%. The matched duration checkpoint differs from the standard jointly selected baseline; do not mix their rows. All configurations use one training seed (6130).

Primary metrics follow the archived shared cs_eval.py. Duration is scored at all true switches, including missed switches. Standard deviation uses ddof=0 across twelve per-pair F1 values. Three-type macro accuracy is primary; two-type values are supplemental. The integrated report attributes teammate mBERT analyses rather than claiming independent recomputation of their predictions.

### Analysis script requirements

`analyze_cases.py`, `supplement_final.py`, `review_cjk_cases.py`, and `merge_xlmr_final_report.py` are original analysis source snapshots, not standalone reproduction tools. They expect the original local workspace layout and saved prediction artifacts in `outputs/`. Copy them to that workspace root before running; the supplement also requires `shared_phase1/vendor/cs_eval.py`. The report merger's teammate HTML path must be set to an available local copy. No raw dataset, weights or complete prediction dumps are included. The older supplement script generates superseded Spanish/Filipino candidates; final cases use `review_cjk_cases.py`.

```sh
python analyze_cases.py
python supplement_final.py
python review_cjk_cases.py
python merge_xlmr_final_report.py
```

These commands analyze saved outputs; they do not train models. Obtain restricted input artifacts from the experiment owner and the dataset's original access process. PDF export uses browser printing of the generated HTML.
