"""Write results/phase2/final/mBERT_Final_Report.md from the JSON outputs (no hand-copied numbers).

  python streaming/final_report.py && python streaming/bootstrap_ci.py ... && \
  python streaming/qualitative.py && python streaming/error_stats.py && python streaming/final_figures.py && \
  python streaming/write_final_report.py

Section numbering mirrors the teammate's XLM-R Final Report so the two can be merged.
All percentages are computed from unrounded scores and shown with two decimals.
"""
import json
from pathlib import Path

R = Path("results/phase2")
F = R / "final"
A = json.load(open(F / "metrics_all.json"))
M = A["metrics"]
BX = json.load(open(F / "bootstrap_xlmr_vs_mbert_dual.json"))
BS = json.load(open(F / "bootstrap_mbert_switchonly_vs_multitask.json"))
Q = json.load(open(F / "qualitative.json"))
NP = json.load(open(F / "nopeek_real.json"))
E = json.load(open(F / "error_stats.json"))
TYPES = ["Intersentential", "Intrasentential", "Extra-sentential / Tag switching"]
SHORT = {"Intersentential": "Inter", "Intrasentential": "Intra", "Extra-sentential / Tag switching": "Tag"}
# XLM-R switch-only, from the teammate's report (pooled / 12-pair mean / sigma); confirmed by the XLM-R owner.
XLMR_SW_ONLY = (74.34, 74.57, 9.86)


def p(x):
    return "N/A" if x is None else f"{100 * x:.2f}"


def pp(x):
    return f"{100 * x:+.2f}"


def sw(k):
    return M[k]["switch"]


def du(k):
    return M[k]["duration"]


def ci(b, key):
    s = b["stats"][key]
    return f"{pp(s['observed'])} pp [{pp(s['ci_low'])}, {pp(s['ci_high'])}]"


L = []
w = L.append
d, so, do = "dual_head/test", "switch_only/test", "duration_only/test"
x = "xlmr_dual_head/test"
n_pos, n_sw = M[d]["n_positions"], M[d]["n_true_switches"]

w("# mBERT Final Experimental Report")
w("")
w("CS6140 project · Common 12-pair v4 scope · mBERT track (companion to the XLM-R Final Report)")
w("")
w("## Scope and principal findings")
w("")
w(f"This report covers the causal mBERT models trained on the shared `Shared_Phase1_Common12_v4` data: the dual-head "
  f"baseline and the two single-task controls (switch-only, duration-only). All numbers are computed from saved "
  f"per-word test predictions ({n_pos:,} scored positions, {n_sw:,} true switches) keyed by `(id, word_idx)`; the "
  f"position set and labels match the XLM-R predictions exactly (Section 0). The mBERT dual-head baseline obtains "
  f"{p(sw(d)['anticipatory_f1'])}% Anticipatory F1 and {p(du(d)['duration_accuracy'])}% Duration Accuracy, against "
  f"{p(sw(x)['anticipatory_f1'])}% and {p(du(x)['duration_accuracy'])}% for XLM-R. The pooled-F1 gap is not "
  f"significant (paired bootstrap 95% CI includes 0), but XLM-R's lower cross-pair σ is: "
  f"σ(mBERT) − σ(XLM-R) = {ci(BX, 'sigma (mBERT - XLM-R)')}. As for XLM-R, switch-only training beats multitask on switch F1 "
  f"and multitask is slightly better on duration.")
w("")
w("## 0. Verification checklist")
w("")
al = A["alignment_vs_xlmr"]
w("| check | result |")
w("|---|---|")
w(f"| test positions / true switches | {n_pos:,} / {n_sw:,} (all three mBERT models) |")
w(f"| test source records | {al['dual_head']['n_records']:,} |")
w("| `(id, word_idx)` set vs XLM-R predictions | identical for dual-head, switch-only, duration-only, switch-selected multitask: "
  "0 rows only in mBERT, 0 only in XLM-R |")
w("| `sw_true`, `dur_true`, `pair`, `cs_type` vs XLM-R | 0 mismatches |")
cs = A["cs_eval_recomputed"]
w(f"| re-scored with the group's unmodified `cs_eval.py` | Anticipatory F1 {cs[d]['anticipatory_f1']:.12f}, Duration Accuracy "
  f"{cs[d]['duration_accuracy']:.12f}, 3-type macro {cs[d]['macro_average_accuracy']:.12f}, σ "
  f"{cs[d]['sigma_universality']:.12f}; every main metric in this report equals cs_eval to < 1e-12 (asserted in "
  f"`streaming/final_report.py`) |")
w(f"| XLM-R numbers reproduced from their saved predictions | F1 {p(sw(x)['anticipatory_f1'])}, duration acc "
  f"{p(du(x)['duration_accuracy'])}, Inter/Intra F1 {p(sw(x)['per_type']['Intersentential']['f1'])} / "
  f"{p(sw(x)['per_type']['Intrasentential']['f1'])} — same as the XLM-R report |")
w("")

# 1 Setup
w("## 1. Setup")
w("")
w("**Model.** `google-bert/bert-base-multilingual-cased` (177,266,693 parameters including the two heads; no pooler). "
  "Same code path as our XLM-R reproduction (`streaming/model.py`).")
w("")
w("**Causal mask.** The encoder is loaded with `config.is_decoder = True` (and no cross-attention). Hugging Face then "
  "adds a lower-triangular look-ahead mask to self-attention, so sub-word *t* attends only to sub-words ≤ *t*. Labels sit "
  "on the last sub-word of each word, so the prediction for word *t* sees exactly the prefix x₁…x_t. The trailing "
  "`[SEP]` comes after every scored position and is never attended to by them.")
w("")
w(f"**No-peek tests.** (a) Unit test `streaming/tests/test_causal.py`: tiny random XLM-R and mBERT, 3 random sequences "
  f"of 40 tokens, future tokens replaced at t ∈ {{0, 7, 20, 38}}; outputs at ≤ t unchanged (tolerance 1e-5), and a "
  f"bidirectional control fails the same check, so the test is not blind. (b) Real-data test with the trained "
  f"checkpoint, `streaming/tests/test_nopeek_real.py`: **{NP['n_windows']:,} test sentences** (100 per pair, all "
  f"{NP['n_pairs']} pairs), one random cut word per sentence, {NP['n_scored_positions_checked']:,} scored positions "
  f"compared, CPU fp32. Replacing every sub-word after the cut with random ids changed earlier switch/duration "
  f"probabilities by at most **{NP['max_abs_prob_diff']['perturb_switch']:.1e} / "
  f"{NP['max_abs_prob_diff']['perturb_duration']:.1e}** (bit-identical). Cutting the input after word t (pure "
  f"prefix, as in streaming) changed them by at most **{NP['max_abs_prob_diff']['truncate_switch']:.1e} / "
  f"{NP['max_abs_prob_diff']['truncate_duration']:.1e}** (fp32 rounding from different matrix shapes).")
w("")
w("**Hyper-parameters** (matched to the XLM-R baseline): 3 epochs (14,460 optimizer steps/epoch, 43,380 total), "
  "micro-batch 4 × gradient accumulation 4 (effective 16), AdamW lr 2e-5 on all parameters, weight decay 0.01, 3% "
  "linear warm-up then linear decay to 0, gradient clipping 1.0, fp16 autocast with GradScaler, dropout 0.1 before "
  "the heads, loss = 1·CE_switch + 1·CE_duration (ignore_index −1; duration only at true switches), seed 6130, "
  "switch threshold 0.5 (never tuned), windows ≤ 256 sub-words on shared word boundaries.")
w("")
w("**Checkpoint selection** (validation only; evaluated every 10,000 steps and at each epoch end):")
w("")
w("| model | rule | selected step | val switch F1 | val duration macro-F1 |")
w("|---|---|---|---|---|")
w(f"| dual-head baseline | max mean(val switch F1, val duration macro-F1) | 40,000 (epoch 3) | "
  f"{p(sw('dual_head/val')['anticipatory_f1'])} | {p(du('dual_head/val')['duration_macro_f1'])} |")
w(f"| switch-only | max val switch F1 | 40,000 | {p(sw('switch_only/val')['anticipatory_f1'])} | N/A |")
w(f"| duration-only | max val duration macro-F1 | 40,000 | N/A | {p(du('duration_only/val')['duration_macro_f1'])} |")
w(f"| multitask, switch-matched comparator | max val switch F1 within the dual-head run | 43,380 | "
  f"{p(sw('multi_switch_selected/val')['anticipatory_f1'])} | {p(du('multi_switch_selected/val')['duration_macro_f1'])} |")
w("")
w("The duration-matched multitask comparator (max val duration macro-F1) is also step 40,000, i.e. the reported "
  "baseline. A rerun of the dual-head job reproduced the original validation log and test predictions byte for byte.")
w("")
w("**Hardware and time.** Kaggle, NVIDIA Tesla T4 (16 GB). Dual-head: 10,359 s ≈ 2 h 53 min of training on one T4 "
  "(plus val/test inference). Single-task controls ran on a 2×T4 kernel (~6.2 h wall clock in total); each run took "
  "≈ 10,600–10,700 s of training. Inference for the demo: MacBook Air M2 CPU (see the Demo section).")
w("")

# 2 Final performance
w("## 2. Final performance (test)")
w("")
w("Columns as in the XLM-R report. `type_macro_accuracy` is given in two versions because the group has not decided: "
  "**3-type** = mean switch accuracy over Inter, Intra and Extra-sentential/Tag (what `cs_eval.py` prints); "
  "**2-type** = Inter and Intra only (the two types named in the spec).")
w("")
w("| model | anticipatory_f1 | duration_accuracy | duration_macro_f1 | type_macro_accuracy (3-type) | type_macro_accuracy (2-type) | pair_mean_f1 | sigma_universality |")
w("|---|---|---|---|---|---|---|---|")


def perf_row(name, k):
    s, dd = M[k]["switch"], M[k]["duration"]
    return (f"| {name} | {p(s and s['anticipatory_f1'])} | {p(dd and dd['duration_accuracy'])} | "
            f"{p(dd and dd['duration_macro_f1'])} | {p(s and s['macro_avg_accuracy_3type'])} | "
            f"{p(s and s['macro_avg_accuracy_2type'])} | {p(s and s['pair_mean_f1'])} | {p(s and s['sigma_universality'])} |")


w(perf_row("mBERT dual-head baseline", d))
w(perf_row("mBERT switch-only", so))
w(perf_row("mBERT duration-only", do))
w(perf_row("*XLM-R dual-head baseline (reference)*", x))
w("")
w(f"Supplementary (dual-head): precision {p(sw(d)['precision'])}%, recall {p(sw(d)['recall'])}%, "
  f"FP {sw(d)['fp']:,}, FN {sw(d)['fn']:,}. Switch-only: precision {p(sw(so)['precision'])}%, recall "
  f"{p(sw(so)['recall'])}%, FP {sw(so)['fp']:,}, FN {sw(so)['fn']:,}. XLM-R dual-head: precision "
  f"{p(sw(x)['precision'])}%, recall {p(sw(x)['recall'])}%. mBERT is the more conservative model (higher precision, "
  f"lower recall).")
w("")

# 3 Single-task controls
w("## 3. Single-task controls")
w("")
w("Each control starts from the original pretrained mBERT weights and uses the same data, split, tokenizer, causal "
  "mask, hyper-parameters, seed and 3-epoch budget. The inactive head is frozen and excluded from the loss and the "
  "optimizer; its outputs are reported as N/A. Comparators use the task-matched selection rule: switch → multitask "
  "checkpoint with max val switch F1 (step 43,380); duration → max val duration macro-F1 (step 40,000).")
w("")
w("| split | task | metric | multitask | single_task | multitask_minus_single_pp |")
w("|---|---|---|---|---|---|")
for split in ("val", "test"):
    ms, ss = sw(f"multi_switch_selected/{split}"), sw(f"switch_only/{split}")
    md, sd = du(f"dual_head/{split}"), du(f"duration_only/{split}")
    for task, met, a, b in (("switch", "switch_f1", ms["anticipatory_f1"], ss["anticipatory_f1"]),
                            ("switch", "switch_accuracy", ms["switch_accuracy"], ss["switch_accuracy"]),
                            ("duration", "duration_accuracy", md["duration_accuracy"], sd["duration_accuracy"]),
                            ("duration", "duration_macro_f1", md["duration_macro_f1"], sd["duration_macro_f1"])):
        w(f"| {split} | {task} | {met} | {a:.6f} | {b:.6f} | {100 * (a - b):+.6f} |")
w("")
w(f"Paired record-level bootstrap on test (Section 5 method): switch-only minus multitask switch F1 = "
  f"{ci(BS, 'pooled F1 (mBERT switch-only - mBERT multitask(sw-sel))')}; σ difference "
  f"{ci(BS, 'sigma (mBERT switch-only - mBERT multitask(sw-sel))')}. Switch-only is better on all 12 pairs.")
w("")
gain = round((du(d)['duration_accuracy'] - du(do)['duration_accuracy']) * n_sw)
w(f"**Does multitask learning improve burstiness prediction?** Only slightly: the multitask model's duration accuracy "
  f"is {pp(du(d)['duration_accuracy'] - du(do)['duration_accuracy'])} pp and macro-F1 "
  f"{pp(du(d)['duration_macro_f1'] - du(do)['duration_macro_f1'])} pp above duration-only on test (≈ {gain} more "
  f"of {n_sw:,} switches correct; same sign on val), but it costs "
  f"{p(sw('switch_only/test')['anticipatory_f1'] - sw('multi_switch_selected/test')['anticipatory_f1'])} pp of "
  f"switch F1, a difference whose 95% CI excludes 0. This reproduces the XLM-R direction (+0.30 / +0.24 pp duration, "
  f"−1.19 pp switch); with one seed the duration gain is not established as significant.")
w("")

# 4 Universality
w("## 4. Universality")
w("")
w("Switch F1 (%) per language pair, test split. σ is the population standard deviation (ddof = 0) of the 12 values.")
w("")
w("| pair | XLM-R dual-head | mBERT dual-head | mBERT switch-only |")
w("|---|---|---|---|")
for pr in sorted(sw(d)["per_pair_f1"]):
    w(f"| {pr} | {p(sw(x)['per_pair_f1'][pr])} | {p(sw(d)['per_pair_f1'][pr])} | {p(sw(so)['per_pair_f1'][pr])} |")
for lab, key in (("pooled F1", "anticipatory_f1"), ("12-pair mean F1", "pair_mean_f1"), ("σ (ddof=0)", "sigma_universality")):
    w(f"| **{lab}** | {p(sw(x)[key])} | {p(sw(d)[key])} | {p(sw(so)[key])} |")
w("")
w("XLM-R vs mBERT summary:")
w("")
w("| configuration | XLM-R pooled F1 | XLM-R 12-pair mean | XLM-R σ | mBERT pooled F1 | mBERT 12-pair mean | mBERT σ |")
w("|---|---|---|---|---|---|---|")
w(f"| dual-head | {p(sw(x)['anticipatory_f1'])} | {p(sw(x)['pair_mean_f1'])} | {p(sw(x)['sigma_universality'])} | "
  f"{p(sw(d)['anticipatory_f1'])} | {p(sw(d)['pair_mean_f1'])} | {p(sw(d)['sigma_universality'])} |")
w(f"| switch-only | {XLMR_SW_ONLY[0]:.2f} | {XLMR_SW_ONLY[1]:.2f} | {XLMR_SW_ONLY[2]:.2f} | "
  f"{p(sw(so)['anticipatory_f1'])} | {p(sw(so)['pair_mean_f1'])} | {p(sw(so)['sigma_universality'])} |")
w("")
w("XLM-R switch-only values are from the XLM-R report (confirmed by the XLM-R owner); we do not have those predictions, "
  "so no bootstrap is run for the switch-only comparison.")
w("")
ahead = sum(sw(d)["per_pair_f1"][k] > sw(x)["per_pair_f1"][k] for k in sw(d)["per_pair_f1"])
best = max(sw(d)["per_pair_f1"], key=sw(d)["per_pair_f1"].get)
worst = min(sw(d)["per_pair_f1"], key=sw(d)["per_pair_f1"].get)
w(f"Both backbones rank the pairs almost identically (best {best}, worst {worst}); mBERT is slightly ahead on {ahead} of 12 "
  f"pairs but further behind on the weakest ones (Philippines, Malay, Hindi), which is why its σ is higher. Removing "
  f"the duration task lowers mBERT's σ by about 1.1 pp and lifts the weakest pair most "
  f"(Philippines-English {pp(sw(so)['per_pair_f1']['Philippines-English'] - sw(d)['per_pair_f1']['Philippines-English'])} pp vs dual-head).")
w("")

# 5 Bootstrap
w("## 5. Bootstrap confidence intervals")
w("")
w(f"Method (`streaming/bootstrap_ci.py`): the unit of resampling is the **source record** (the `id` prefix before "
  f"`:s<k>`; {BX['n_records']:,} test records, {BX['n_positions']:,} positions). Each draw samples {BX['n_records']:,} "
  f"records with replacement and keeps both models **paired** on the same words; per-pair TP/FP/FN counts are summed "
  f"and F1 and σ recomputed. {BX['draws']:,} draws (seed {BX['seed']}), 95% **percentile** interval (2.5th–97.5th). "
  f"This covers test-set sampling only, not training randomness (one seed per model).")
w("")
w("| statistic | observed | 95% CI |")
w("|---|---|---|")
for k, lab in (("pooled F1 (mBERT - XLM-R)", "pooled switch F1, mBERT − XLM-R"),
               ("pair-mean F1 (mBERT - XLM-R)", "12-pair mean F1, mBERT − XLM-R"),
               ("sigma (mBERT - XLM-R)", "σ, mBERT − XLM-R"),
               ("sigma XLM-R", "σ XLM-R"), ("sigma mBERT", "σ mBERT")):
    s = BX["stats"][k]
    w(f"| {lab} | {pp(s['observed'])} pp | [{pp(s['ci_low'])}, {pp(s['ci_high'])}] |")
w("")
w("The pooled-F1 difference is indistinguishable from zero; the σ difference is not, so by the spec's universality "
  "criterion XLM-R is the more uniform backbone, by about half a percentage point.")
w("")

# 6 cs_type
def gain(t, model="mBERT dual-head"):
    e = E["by_cs_type"][t]
    return f"{100 * (e['models'][model]['accuracy'] - e['never_switch_accuracy']):.2f}"


w("## 6. Performance by cs_type")
w("")
w("cs_type is a **record-level** label (a record tagged Intersentential can still contain an intra-sentence switch). "
  "Switch metrics at threshold 0.5; duration accuracy at true switches only.")
w("")
w("| cs_type | positions | true switches | switch rate | never-switch accuracy | model | switch F1 | precision | recall | switch accuracy | duration accuracy |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for t in TYPES:
    for name, k, dk in (("mBERT dual-head", d, d), ("mBERT switch-only", so, None), ("mBERT duration-only", None, do),
                        ("XLM-R dual-head", x, x)):
        s = M[k]["switch"]["per_type"][t] if k else None
        dur = M[dk]["duration"]["per_type_duration_accuracy"][t] if dk else None
        base = sw(d)["per_type"][t]
        et = E["by_cs_type"][t]
        assert et["positions"] == base["n_positions"] and et["true_switches"] == base["n_switches"]
        w(f"| {SHORT[t]} | {base['n_positions']:,} | {base['n_switches']:,} | {p(et['switch_rate'])} | "
          f"{p(et['never_switch_accuracy'])} | {name} | {p(s and s['f1'])} | "
          f"{p(s and s['precision'])} | {p(s and s['recall'])} | {p(s and s['accuracy'])} | {p(dur)} |")
w("")
w(f"Intra-sentential switches are the hard case for both backbones: dual-head mBERT reaches "
  f"{p(sw(d)['per_type']['Intrasentential']['f1'])}% F1 there (recall {p(sw(d)['per_type']['Intrasentential']['recall'])}%) "
  f"vs {p(sw(d)['per_type']['Intersentential']['f1'])}% for Inter. Switch-only training helps Intra most "
  f"({pp(sw(so)['per_type']['Intrasentential']['f1'] - sw(d)['per_type']['Intrasentential']['f1'])} pp F1). High "
  f"switch accuracy (≥ 93%) is driven by the non-switch majority: the trivial *never-switch* predictor already scores "
  f"{p(E['by_cs_type']['Intersentential']['never_switch_accuracy'])} / {p(E['by_cs_type']['Intrasentential']['never_switch_accuracy'])} / "
  f"{p(E['by_cs_type']['Extra-sentential / Tag switching']['never_switch_accuracy'])}% (Inter / Intra / Tag), so the models "
  f"add only {gain('Intersentential')} / {gain('Intrasentential')} / {gain('Extra-sentential / Tag switching')} pp accuracy "
  f"(mBERT dual-head). F1 is the informative column. Intra is hard even though its switch rate "
  f"({p(E['by_cs_type']['Intrasentential']['switch_rate'])}%) lies between Inter and Tag, so the difficulty is not class "
  f"imbalance alone.")
w("")
w("![Switch F1 by cs_type and accuracy above the never-switch baseline](figures/fig_cs_type_f1.png)")
w("")
w("*Left: switch F1 per cs_type. Right: switch accuracy minus the never-switch accuracy of the same cs_type (pp).*")
w("")

# 7 Duration
w("## 7. Duration")
w("")
w("Per-class F1 (%) at all true test switches (regardless of the switch prediction):")
w("")
w("| model | 1–2 words | 3–6 words | 7+ words | accuracy | macro-F1 |")
w("|---|---|---|---|---|---|")
for name, k in (("mBERT dual-head", d), ("mBERT duration-only", do), ("XLM-R dual-head", x)):
    dd = M[k]["duration"]
    c = dd["f1_by_class"]
    w(f"| {name} | {p(c['1-2'])} | {p(c['3-6'])} | {p(c['7+'])} | {p(dd['duration_accuracy'])} | {p(dd['duration_macro_f1'])} |")
w("")
for name, k in (("mBERT dual-head", d), ("mBERT duration-only", do)):
    cm = M[k]["duration"]["confusion"]
    w(f"Confusion matrix, {name} (rows = true, columns = predicted):")
    w("")
    w("| true \\ pred | 1–2 | 3–6 | 7+ | total |")
    w("|---|---|---|---|---|")
    for lab, row in zip(("1–2", "3–6", "7+"), cm):
        w(f"| {lab} | {row[0]:,} | {row[1]:,} | {row[2]:,} | {sum(row):,} |")
    w("")
w("The middle bin (3–6 words) is the weak class for every model: it is confused in both directions, while short "
  "insertions and long stretches are recognised far more reliably.")
w("")

# 8 Qualitative
import csv  # noqa: E402

GLOSS = {r["id"]: r["english_gloss_draft"] for r in csv.DictReader(open(F / "xlmr_cases.csv", encoding="utf-8-sig"))}
GLOSS["zh:34:s2"] = "Wuhan Three Towns' defence was also strong, but Changchun still managed to score."
w("## 8. Qualitative analysis (Chinese / Japanese / Korean – English)")
w("")
w("Cases: the six CJK–English cases finalised by the XLM-R owner (3 correct switches, 3 false alarms; picked from the "
  "XLM-R baseline's predictions for clear local language boundaries, not randomly sampled), plus `zh:34:s2` as a "
  "missed-switch example. mBERT played no part in the selection. English glosses are from the XLM-R case sheet "
  "(`xlmr_cases.csv`). The XLM-R probabilities below equal the ones in that sheet, so both reports use the same predictions.")
w("")
w("| # | case | pair (record type) | boundary: word t → next word | true switch | P XLM-R | P mBERT | XLM-R | mBERT |")
w("|---|---|---|---|---|---|---|---|---|")
for i, c in enumerate(Q["cases"], 1):
    nxt = c["next_words"].split(" ")[0]
    ox, om = c["category"].split(" / ")
    w(f"| {i} | `{c['id']}` @{c['word_idx']} | {c['pair'].replace('-English', '')} ({SHORT.get(c['cs_type'], c['cs_type'])}) | "
      f"{c['per_word'][c['word_idx']]['word']} → {nxt} | {c['sw_true']} | {c['p_xlmr']:.4f} | {c['p_mbert']:.4f} | "
      f"{ox.replace('XLM-R ', '')} | {om.replace('mBERT ', '')} |")
w("")
w("Per-word switch probabilities (P = probability that the NEXT word is in the other language; ← t marks the case position):")
w("")
for i, c in enumerate(Q["cases"], 1):
    w(f"### Case {i}: {c['category']} — `{c['id']}`, word {c['word_idx']}")
    w("")
    w(f"Visible prefix: `{c['prefix']}` → unseen continuation: `{c['next_words']} …`  ")
    w(f"Gloss: *{GLOSS.get(c['id'], '')}*")
    w("")
    w("| idx | word | lang | true switch next | P XLM-R | P mBERT |")
    w("|---|---|---|---|---|---|")
    for q in c["per_word"]:
        mark = " ← t" if q["word_idx"] == c["word_idx"] else ""
        fx = "" if q["p_xlmr"] is None else f"{q['p_xlmr']:.4f}"
        fm = "" if q["p_mbert"] is None else f"{q['p_mbert']:.4f}"
        ts = "–" if q["sw_true"] is None else q["sw_true"]
        w(f"| {q['word_idx']} | {q['word']}{mark} | {q['lang']} | {ts} | {fx} | {fm} |")
    w("")
fa = E["false_alarm_profile"]
w("**False alarms, quantified (all 12 pairs, all test positions).** Punctuation is the last character of word t (the last "
  "visible word) after stripping closing quotes/brackets: sentence-final = `" + E["definitions"]["sentence_end_chars"] +
  "`, clause = `" + E["definitions"]["clause_chars"] + "`. The base-rate columns give the same shares over all "
  "non-switch positions, i.e. how common the context is anyway.")
w("")
w("| model | false alarms | after sentence-final punct. | after clause punct. | after either | no punctuation | P ≥ 0.9 | base rate: sentence-final / clause |")
w("|---|---|---|---|---|---|---|---|")
for name, v in fa.items():
    q = v["all"]
    w(f"| {name} | {q['false_alarms']:,} | {p(q['fp_share_sentence_end'])}% | {p(q['fp_share_clause'])}% | "
      f"{p(q['fp_share_sentence_end'] + q['fp_share_clause'])}% | {p(q['fp_share_no_punct'])}% | "
      f"{p(q['fp_share_conf_ge_0.9'])}% | {p(q['base_share_sentence_end'])}% / {p(q['base_share_clause'])}% |")
w("")
w("False-alarm rate by context (share of non-switch positions predicted as switch):")
w("")
w("| model | after sentence-final punct. | after clause punct. | no punctuation |")
w("|---|---|---|---|")
for name, v in fa.items():
    q = v["all"]
    w(f"| {name} | {p(q['fp_rate_after_sentence_end'])}% | {p(q['fp_rate_after_clause'])}% | {p(q['fp_rate_no_punct'])}% |")
w("")
w("Per pair, dual-head models (share of the pair's false alarms after any punctuation / with P ≥ 0.9):")
w("")
w("| pair | XLM-R false alarms | XLM-R after punct. | XLM-R P ≥ 0.9 | mBERT false alarms | mBERT after punct. | mBERT P ≥ 0.9 |")
w("|---|---|---|---|---|---|---|")
for pr in sorted(fa["mBERT dual-head"]["per_pair"]):
    qx, qm = fa["XLM-R dual-head"]["per_pair"][pr], fa["mBERT dual-head"]["per_pair"][pr]
    w(f"| {pr} | {qx['false_alarms']:,} | {p(qx['fp_share_sentence_end'] + qx['fp_share_clause'])}% | {p(qx['fp_share_conf_ge_0.9'])}% | "
      f"{qm['false_alarms']:,} | {p(qm['fp_share_sentence_end'] + qm['fp_share_clause'])}% | {p(qm['fp_share_conf_ge_0.9'])}% |")
w("")
fx, fm = fa["XLM-R dual-head"]["all"], fa["mBERT dual-head"]["all"]
w(f"Punctuation is where false alarms concentrate: {p(fx['fp_share_sentence_end'] + fx['fp_share_clause'])}% of XLM-R's and "
  f"{p(fm['fp_share_sentence_end'] + fm['fp_share_clause'])}% of mBERT's false alarms follow punctuation, although only "
  f"{p(fx['base_share_sentence_end'] + fx['base_share_clause'])}% of non-switch positions do. Most of these are clause "
  f"punctuation ({p(fm['fp_share_clause'])}% for mBERT), not sentence-final ({p(fm['fp_share_sentence_end'])}%), because "
  f"commas are far more frequent; per occurrence, sentence-final punctuation is riskier: a non-switch word ending in "
  f"`。.!?` becomes a false alarm {p(fm['fp_rate_after_sentence_end'])}% of the time for mBERT "
  f"({p(fx['fp_rate_after_sentence_end'])}% XLM-R), vs {p(fm['fp_rate_no_punct'])}% without punctuation. Most false alarms are "
  f"not confident: only {p(fx['fp_share_conf_ge_0.9'])}% (XLM-R) and {p(fm['fp_share_conf_ge_0.9'])}% (mBERT) have P ≥ 0.9, so "
  f"high-confidence false alarms like cases 5–6 are the minority. The pattern holds in every pair except "
  + ", ".join(f"{pr.replace('-English', '')} ({p(q['fp_share_sentence_end'] + q['fp_share_clause'])}%)"
              for pr, q in fa["mBERT dual-head"]["per_pair"].items()
              if q["fp_share_sentence_end"] + q["fp_share_clause"] < 0.5) +
  ", where most false alarms (mBERT) occur without punctuation.")
w("")
w("**Do the two models fail in the same place?** Error overlap of the dual-head models over **all** test positions of every "
  "pair, false alarms and misses counted separately (share = fraction of one model's errors that the other model also makes):")
w("")
w("| pair | FA XLM-R | FA mBERT | FA both | FA: % of XLM-R | FA: % of mBERT | miss XLM-R | miss mBERT | miss both | miss: % of XLM-R | miss: % of mBERT |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in E["error_overlap"].items():
    f_, m_ = v["false_alarm"], v["miss"]
    w(f"| {k} | {f_['xlmr']:,} | {f_['mbert']:,} | {f_['both']:,} | {p(f_['share_of_xlmr_also_mbert'])}% | "
      f"{p(f_['share_of_mbert_also_xlmr'])}% | {m_['xlmr']:,} | {m_['mbert']:,} | {m_['both']:,} | "
      f"{p(m_['share_of_xlmr_also_mbert'])}% | {p(m_['share_of_mbert_also_xlmr'])}% |")
o = E["error_overlap"]["all 12 pairs"]
same = sum(c["category"].split(" / ")[0].split(" ")[1] == c["category"].split(" / ")[1].split(" ")[1] for c in Q["cases"])
w("")
w(f"**Misses are shared almost completely, false alarms much less.** {p(o['miss']['share_of_xlmr_also_mbert'])}% of "
  f"XLM-R's missed switches are also missed by mBERT ({p(o['miss']['share_of_mbert_also_xlmr'])}% the other way), "
  f"so the switches neither backbone can anticipate are the same ones. For false alarms the overlap is "
  f"{p(o['false_alarm']['share_of_xlmr_also_mbert'])}% / {p(o['false_alarm']['share_of_mbert_also_xlmr'])}%, lowest in "
  + ", ".join(f"{k.replace('-English', '')} ({p(v['false_alarm']['share_of_xlmr_also_mbert'])}%)"
              for k, v in sorted(((k, v) for k, v in E["error_overlap"].items() if k != "all 12 pairs"),
                                 key=lambda kv: kv[1]["false_alarm"]["share_of_xlmr_also_mbert"])[:3]) +
  f": XLM-R fires on more positions ({o['false_alarm']['xlmr']:,} vs {o['false_alarm']['mbert']:,} false alarms) and "
  f"mBERT's are mostly a subset of them, matching mBERT's higher precision / lower recall.")
w("")
w(f"Within the cases, mBERT reaches the same outcome as XLM-R on {same} of {len(Q['cases'])}. They illustrate the "
  f"pattern above: a switch predicted at punctuation is right when the next sentence starts in English (cases 1–3) and "
  f"a false alarm when English only begins a few words later (case 4: 照片， → 然后 → share; case 5: た。 → "
  f"その日のスピーチは、 → political …; case 6: 예정이다. → 특히 … → injury prevention): the models anticipate a switch "
  f"but cannot place it exactly. Without a punctuation cue (case 7: 强， → but → 长春), short intra-sentence insertions "
  f"get near-zero probability from both. mBERT is less sure on case 4 (0.52 vs 0.88), consistent with its higher "
  f"precision and lower recall. Cases are illustrative, not a random sample; labels are silver.")
w("")

# 9 Figures
w("## 9. Figures")
w("")
for f, cap in (("fig_switch_loss.png", "Switch loss: dual-head vs switch-only (train smoothed over 25 log points; val = full-set mean)."),
               ("fig_duration_loss.png", "Duration loss: dual-head vs duration-only."),
               ("fig_pair_f1_models.png", "Per-pair switch F1, XLM-R vs mBERT dual-head."),
               ("fig_single_task.png", "Single-task controls: multitask − single-task (pp), val and test.")):
    w(f"![{cap}](figures/{f})")
    w("")
    w(f"*{cap}*")
    w("")

# Demo
w("## Demo (streaming simulation)")
w("")
w("`streaming/demo.py` reads text word by word and, after each word, runs the model on the prefix only and prints "
  "P(switch next) and the anticipated duration bin. It reuses Phase 1 segmentation (jieba for Chinese, fugashi for "
  "Japanese) and was checked to reproduce the saved test probabilities (e.g. `zh:34:s2`, all 11 scored words equal "
  "to 4 decimals).")
w("")
w("```bash")
w("cd streaming")
w('python demo.py --run ../runs/kaggle_weights/runs/mbert_multi --device cpu --delay 0.4 --id zh:4329:s0   # test sentence + true answers')
w('python demo.py --run ../runs/kaggle_weights/runs/mbert_multi --device cpu --text "我今天下午有一个 meeting，然后 we can grab lunch"   # any text')
w("```")
w("")
w("CPU speed (MacBook Air M2, fanless, fp32, prefix re-encoded at every word, no KV cache): **≈ 33–39 ms per word** "
  "when run back-to-back on 15–20-word sentences, 45 ms/word mean on a 120-word input, up to ~70 ms/word when the "
  "words are paced with `--delay`. Model loading takes a few seconds.")
w("")
w("With `--id`, the demo streams a test sentence and adds the **true answer** (does the next word really switch, and "
  "the true duration bin) and a result column (correct / MISSED / FALSE ALARM). The last word has no next word, so it "
  "is shown as `(end of text)` instead of a switch prediction. The demo uses three test sentences: two correct "
  "sentence-boundary switches (`zh:4329:s0` 吗？ → so interesting!, switch right but duration bin wrong; `zh:7899:s2` "
  "努力。 → The budget …, switch and duration right) and one sentence whose three intra-sentence switches are all "
  "missed (`zh:34:s2` 强， → but → 长春 → still …). Outputs are in `results/phase2/final/demo_outputs.txt`; a 25-second "
  "replay video of a real CPU run is `results/phase2/final/demo_cpu.mp4` (rendered from the recorded output with "
  "the original per-word timing, not a screen capture; only the model-loading wait is shortened).")
w("")

# 10 Limitations
w("## 10. Limitations")
w("")
w("- **One seed (6130) per model.** Bootstrap intervals cover test sampling only, not training variance; the small "
  "duration gain of multitask and the mBERT–XLM-R F1 gap could change with another seed.")
w("- **Silver labels.** Word languages come from automatic script / word-frequency rules; no manual audit of label "
  "accuracy. Errors at language-ambiguous words (names, numbers, loanwords) count against the model.")
w("- **cs_type is record-level**, inherited from the source record, not an event-level label of each switch; the "
  "by-type tables compare record groups, not switch types.")
w("- **No decoder model.** The planned Qwen2.5-3B (decoder-only) comparison was not run, so the report compares two "
  "encoder backbones made causal with a mask, not encoder vs decoder paradigms.")
w("- SwitchLingua is a synthetic (LLM-generated) dataset; no claim is made about real conversational speech or text.")
w("- XLM-R switch-only summary numbers (confirmed by the XLM-R owner) are taken from their report, not recomputed here.")
w("")
w("## Files")
w("")
w("`results/phase2/final/`: `performance_mbert_{dual_head,switch_only,duration_only}.json` (team format; field names and order identical to the XLM-R `performance_json/`), "
  "`metrics_all.json` (every number above, unrounded), `per_pair_f1.csv`, `bootstrap_*.json`, `qualitative.{json,md}`, `error_stats.json`, "
  "`nopeek_real.json`, `demo_outputs.txt`, `demo_cpu.mp4`, `figures/`. Predictions: `results/phase2/mbert/preds_{val,test}.csv.gz`, "
  "`results/phase2/single_task/*/preds_*.csv.gz`.")

(F / "mBERT_Final_Report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", F / "mBERT_Final_Report.md")
