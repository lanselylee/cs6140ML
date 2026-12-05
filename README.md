# cs6140ML

CS6140 Machine Learning course project: a benchmark for **code-switching prediction**. Given only
a text prefix, can a language model tell whether the next token switches language?
Data: SwitchLingua, 12 X-English pairs.

Status: round 1-2 evaluated a commercial LLM (Claude) as a pilot. The final phase trains causal
multilingual encoders (XLM-R, mBERT) with a switch head and a duration head on the shared
`Shared_Phase1_Common12_v4` word-level data (12 pairs). mBERT final report:
[`results/phase2/final/mBERT_Final_Report.md`](results/phase2/final/mBERT_Final_Report.md).

## Reproducing the mBERT final report

The SwitchLingua text and the shared Phase 1 package are **not** in this repo. Put the team's
`Shared_Phase1_Common12_v4` folder at `data/Shared_Phase1_Common12_v4/` (it contains `labels/`,
`encoded/` and the group's `code/vendor/cs_eval.py`).

```bash
pip install -r streaming/requirements.txt

# 1. training (GPU; we used Kaggle T4, ~2 h 53 min per model), see streaming/README.md
python streaming/encode_model.py --data_root data/Shared_Phase1_Common12_v4 --model mbert
bash streaming/run_all.sh data/Shared_Phase1_Common12_v4 runs mbert          # dual-head
for T in switch duration multi; do bash streaming/run_single_task.sh data/Shared_Phase1_Common12_v4 runs $T; done

# 2. every number, table and figure (CPU, from the committed predictions in results/phase2/)
python streaming/final_report.py           # metrics + team Performance JSONs + alignment/cs_eval checks
python streaming/bootstrap_ci.py --xlmr_preds results/phase2/xlmr_baseline/test_predictions.csv.gz \
    --mbert_preds results/phase2/mbert/preds_test.csv.gz --json results/phase2/final/bootstrap_xlmr_vs_mbert_dual.json
python streaming/bootstrap_ci.py --xlmr_preds results/phase2/single_task/mbert_multi/preds_test_switch.csv.gz \
    --mbert_preds results/phase2/single_task/mbert_switch/preds_test_switch.csv.gz \
    --a_name "mBERT multitask(sw-sel)" --b_name "mBERT switch-only" \
    --json results/phase2/final/bootstrap_mbert_switchonly_vs_multitask.json
python streaming/final_figures.py
python streaming/qualitative.py --cases zh:7899:s2@13 ja:7524:s1@19 ko:1051:s1@6 zh:1845:s3@6 ja:6526:s2@12 ko:6520:s0@8 zh:34:s2@6
python streaming/write_final_report.py     # writes results/phase2/final/mBERT_Final_Report.md
python streaming/report_html.py            # self-contained HTML copy

# 3. checks that need the trained weights (best.pt, ~700 MB, not committed; kept in the Kaggle
#    kernel output lanselylee/cs6140-mbert-single-task, folder runs/mbert_multi)
python streaming/tests/test_causal.py                                   # unit no-peek test
python streaming/tests/test_nopeek_real.py --run RUN --out results/phase2/final/nopeek_real.json
cd streaming && python demo.py --run RUN --device cpu --delay 0.4 --id zh:4329:s0   # or --text "any sentence"
```

Main metrics are scored with the group's unmodified `cs_eval.py`; `final_report.py` asserts
that its own numbers match cs_eval and that the `(id, word_idx)` positions and labels match the
XLM-R predictions exactly (481,277 test positions, 38,972 true switches).

## Project Structure

```
cs6140ML/
├── cs_sample.py        # sampling + automatic language labeling (12 pairs)
├── cs_predict.py       # run an LLM on the samples, then score it
├── cs_extrapolate.py   # estimate full-data scores from the balanced samples
├── samples/            # shared balanced samples (800 per pair) + few-shot examples
├── preds/              # model predictions (jsonl)
├── results/            # result tables per model / method
├── streaming-code-switching.ipynb   # notebook experiments
└── data/               # raw SwitchLingua data (not committed)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Code-switching prediction benchmark (`cs_predict.py`)

Asks an LLM, given only a text prefix, whether the next token switches language
(and if so, for how long). Data: SwitchLingua, 12 X-English pairs:

| code | pair | code | pair | code | pair |
|---|---|---|---|---|---|
| zh | Chinese | ar | Arabic | es | Spanish |
| ja | Japanese | ru | Russian | it | Italian |
| ko | Korean | fr | French | ms | Malay |
| hi | Hindi (Devanagari + romanized Hinglish) | de | German | tl | Filipino |

The shared samples are already committed in `samples/` (800 per pair: 400 switches + 400
non-switches, one position per conversation). **Everyone runs on these same files**, so
results from Claude / GPT / Gemini are directly comparable.

```bash
pip install -r requirements.txt

# 1. run one model on all 12 pairs (results go to preds/, safe to stop and rerun - it resumes)
python cs_predict.py run --provider anthropic --model claude-opus-5-5 --effort low
python cs_predict.py run --provider openai --model gpt-4o --temperature 0
python cs_predict.py run --provider openai --model gemini-2.5-flash \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --api-key-env GEMINI_API_KEY
#    only some pairs: add  --pairs zh hi fr

# 2. score
python cs_predict.py eval --model claude-opus-5-5
```

`--provider openai` works with any OpenAI-compatible endpoint (OpenAI, DeepSeek, Qwen, Gemini, OpenRouter...).
Never commit API keys - pass them via environment variables.

### Re-creating the samples (normally not needed)

Download SwitchLingua_text from Hugging Face into `data/SwitchLingua_text/`, then
`python cs_sample.py` (same seed -> identical files). How tokens and language labels are
built for each pair is documented at the top of `cs_sample.py`. SwitchLingua has no
word-level gold labels, so labels are automatic: by script for zh/ja/ko/ar/ru, by word
frequency + lingua for the Latin-script pairs, and by an in-domain word list for Hinglish.
Only confidently labelled tokens are used as sample positions.
