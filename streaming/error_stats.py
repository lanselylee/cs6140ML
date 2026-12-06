"""Error statistics for the mBERT final report (sections 6 and 8).

  python streaming/error_stats.py

1. False-alarm profile (all 12 pairs): of each model's false alarms (true 0, predicted 1), the share whose word t
   ends with sentence-final punctuation, with clause punctuation, or with neither; and the share with P(switch) >= 0.9.
   The same punctuation shares over ALL non-switch positions are given as the base rate, so "FPs sit after
   punctuation" can be compared with how common punctuation is anyway.
2. Error overlap XLM-R vs mBERT dual-head for every pair, false alarms and misses counted separately.
3. Per-cs_type switch rate and the accuracy of the trivial "never switch" predictor, plus a grouped bar chart.

Writes results/phase2/final/error_stats.json and figures/fig_cs_type_f1.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results/phase2")
OUT = R / "final"
DATA = Path("data/Shared_Phase1_Common12_v4/labels/test_labels.jsonl")
SENT_END = set("。！？.!?…؟।")
CLAUSE = set("，,、;；:：،")
TRAIL = "\"'”’」』)）]】》>»"  # closing quotes/brackets stripped before looking at the last character
HIGH = 0.9
TYPES = ["Intersentential", "Intrasentential", "Extra-sentential / Tag switching"]
SHORT = {"Intersentential": "Inter", "Intrasentential": "Intra", "Extra-sentential / Tag switching": "Tag"}
MODELS = {"XLM-R dual-head": R / "xlmr_baseline/test_predictions.csv.gz",
          "mBERT dual-head": R / "mbert/preds_test.csv.gz",
          "mBERT switch-only": R / "single_task/mbert_switch/preds_test_switch.csv.gz"}
BLUE, ORANGE, TEAL, TEXT, MUTED, GRID = "#257de0", "#f47230", "#1a9e8f", "#191919", "#666666", "#e6e6e6"


def punct_class(word):
    ch = word.rstrip(TRAIL)[-1:] if word.rstrip(TRAIL) else ""
    return "sentence_end" if ch in SENT_END else "clause" if ch in CLAUSE else "none"


def fp_profile(df):
    fp = df[(df.sw_true == 0) & (df.sw_pred == 1)]
    neg = df[df.sw_true == 0]
    n = len(fp)
    return {"false_alarms": n, "non_switch_positions": len(neg),
            "fp_share_sentence_end": float((fp.punct == "sentence_end").mean()) if n else None,
            "fp_share_clause": float((fp.punct == "clause").mean()) if n else None,
            "fp_share_no_punct": float((fp.punct == "none").mean()) if n else None,
            "fp_share_conf_ge_0.9": float((fp.sw_prob >= HIGH).mean()) if n else None,
            "fp_share_sentence_end_and_conf_ge_0.9": float(((fp.punct == "sentence_end") & (fp.sw_prob >= HIGH)).mean()) if n else None,
            "base_share_sentence_end": float((neg.punct == "sentence_end").mean()),
            "base_share_clause": float((neg.punct == "clause").mean()),
            # how often a non-switch position after sentence-final punctuation becomes a false alarm
            "fp_rate_after_sentence_end": float(fp_rate(neg, "sentence_end")),
            "fp_rate_after_clause": float(fp_rate(neg, "clause")),
            "fp_rate_no_punct": float(fp_rate(neg, "none"))}


def fp_rate(neg, cls):
    g = neg[neg.punct == cls]
    return (g.sw_pred == 1).mean() if len(g) else float("nan")


def overlap(x, m):
    out = {}
    for kind, sel in (("false_alarm", lambda d: (d.sw_true == 0) & (d.sw_pred == 1)),
                      ("miss", lambda d: (d.sw_true == 1) & (d.sw_pred == 0))):
        ex, em = sel(x).values, sel(m).values
        both = int((ex & em).sum())
        out[kind] = {"xlmr": int(ex.sum()), "mbert": int(em.sum()), "both": both,
                     "share_of_xlmr_also_mbert": both / ex.sum() if ex.sum() else None,
                     "share_of_mbert_also_xlmr": both / em.sum() if em.sum() else None,
                     "jaccard": both / (ex | em).sum() if (ex | em).sum() else None}
    return out


def type_table(dfs):
    rows = {}
    base = dfs["mBERT dual-head"]
    for t in TYPES:
        g = base[base.cs_type == t]
        r = {"positions": len(g), "true_switches": int(g.sw_true.sum()), "switch_rate": float(g.sw_true.mean()),
             "never_switch_accuracy": float((g.sw_true == 0).mean()), "models": {}}
        for name, df in dfs.items():
            h = df[df.cs_type == t]
            tp = int(((h.sw_true == 1) & (h.sw_pred == 1)).sum())
            fp = int(((h.sw_true == 0) & (h.sw_pred == 1)).sum())
            fn = int(((h.sw_true == 1) & (h.sw_pred == 0)).sum())
            r["models"][name] = {"f1": 2 * tp / (2 * tp + fp + fn), "accuracy": float((h.sw_true == h.sw_pred).mean())}
        rows[t] = r
    return rows


def type_figure(tt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    names, colors = list(MODELS), [BLUE, ORANGE, TEAL]
    xs = range(len(TYPES))
    wdt = 0.26
    for j, (name, c) in enumerate(zip(names, colors)):
        f1 = [100 * tt[t]["models"][name]["f1"] for t in TYPES]
        gain = [100 * (tt[t]["models"][name]["accuracy"] - tt[t]["never_switch_accuracy"]) for t in TYPES]
        pos = [i + (j - 1) * wdt for i in xs]
        axes[0].bar(pos, f1, wdt, color=c, label=name)
        axes[1].bar(pos, gain, wdt, color=c)
        for ax, vals in ((axes[0], f1), (axes[1], gain)):
            top = ax is axes[0] and 1.0 or 0.1
            for px, v in zip(pos, vals):
                ax.text(px, v + top, f"{v:.1f}", ha="center", fontsize=8, color=TEXT)
    labels = [f"{SHORT[t]}\nswitch rate {100 * tt[t]['switch_rate']:.1f}%\n"
              f"never-switch acc {100 * tt[t]['never_switch_accuracy']:.1f}%" for t in TYPES]
    for ax, title, ylab in ((axes[0], "Switch F1 by cs_type", "F1 (%)"),
                            (axes[1], "Accuracy above the never-switch baseline", "accuracy gain (pp)")):
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_ylabel(ylab)
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(0, 9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "figures/fig_cs_type_f1.png", dpi=160)
    plt.close(fig)


def main():
    words = {}
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            words[r["id"]] = r["words"]
    dfs = {}
    for name, path in MODELS.items():
        df = pd.read_csv(path).sort_values(["id", "word_idx"]).reset_index(drop=True)
        dfs[name] = df
    ref = dfs["mBERT dual-head"]
    punct = [punct_class(words[i][w]) for i, w in zip(ref.id, ref.word_idx)]
    for name, df in dfs.items():
        assert (df.id.values == ref.id.values).all() and (df.word_idx.values == ref.word_idx.values).all(), name
        df["punct"] = punct

    fpp = {name: {"all": fp_profile(df), "per_pair": {pr: fp_profile(g) for pr, g in df.groupby("pair")}}
           for name, df in dfs.items()}
    x, m = dfs["XLM-R dual-head"], dfs["mBERT dual-head"]
    ov = {pr: overlap(x[x.pair == pr], m[m.pair == pr]) for pr in sorted(x.pair.unique())}
    ov["all 12 pairs"] = overlap(x, m)
    tt = type_table(dfs)
    type_figure(tt)
    out = {"definitions": {"sentence_end_chars": "".join(sorted(SENT_END)), "clause_chars": "".join(sorted(CLAUSE)),
                           "stripped_trailing": TRAIL, "high_confidence": HIGH,
                           "punctuation_of": "last character of word t (the last visible word), after stripping closing quotes/brackets"},
           "false_alarm_profile": fpp, "error_overlap": ov, "by_cs_type": tt}
    json.dump(out, open(OUT / "error_stats.json", "w"), ensure_ascii=False, indent=2)
    for name, v in fpp.items():
        a = v["all"]
        print(f"{name}: FP {a['false_alarms']:,}  sent-end {100*a['fp_share_sentence_end']:.1f}%  clause "
              f"{100*a['fp_share_clause']:.1f}%  none {100*a['fp_share_no_punct']:.1f}%  p>=0.9 "
              f"{100*a['fp_share_conf_ge_0.9']:.1f}%  | base sent-end {100*a['base_share_sentence_end']:.1f}% "
              f"clause {100*a['base_share_clause']:.1f}%  | FP rate sent-end {100*a['fp_rate_after_sentence_end']:.2f}% "
              f"clause {100*a['fp_rate_after_clause']:.2f}% none {100*a['fp_rate_no_punct']:.2f}%")
    for pr, v in ov.items():
        print(pr, {k: (d["xlmr"], d["mbert"], d["both"], round(100 * d["share_of_xlmr_also_mbert"], 1)) for k, d in v.items()})
    for t, r in tt.items():
        print(SHORT[t], f"rate {100*r['switch_rate']:.2f}%  never-switch acc {100*r['never_switch_accuracy']:.2f}%")


if __name__ == "__main__":
    main()
