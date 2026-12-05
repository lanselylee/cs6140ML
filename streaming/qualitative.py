"""Qualitative Chinese-English cases: per-word switch probabilities of XLM-R and mBERT.

  python streaming/qualitative.py                       # auto-pick one case per category
  python streaming/qualitative.py --cases zh:12:s0@7 zh:99:s1@3 ...   # exact (id@word_idx) cases

The four categories follow the XLM-R Final Report (Case_Analysis.html):
  A success at a sentence boundary   (word t ends a sentence, true switch, XLM-R predicts switch)
  B false alarm at a sentence boundary (word t ends a sentence, no switch, XLM-R predicts switch)
  C missed switch after "but"         (word t == "but", true switch, XLM-R predicts no switch)
  D missed short insertion after "the" (word t == "the", true switch with a 1-2 word burst, XLM-R misses)
Auto-pick is chosen from XLM-R's predictions only (never mBERT's), taking the shortest
instance in each category (ties by id), so the mBERT side is not cherry-picked.
For each category it also reports, over ALL zh-en positions in that category, how often
mBERT makes the same decision as XLM-R. Writes results/phase2/final/qualitative.{json,md}.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

R = Path("results/phase2")
PAIR = "Chinese-English"
SENT_END = tuple("。！？.!?")


def outcome(y, p):
    return {(1, 1): "TP (correct switch)", (0, 1): "FP (false alarm)", (1, 0): "FN (missed switch)",
            (0, 0): "TN (correct no-switch)"}[(int(y), int(p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/Shared_Phase1_Common12_v4")
    ap.add_argument("--cases", nargs="*", help="id@word_idx, e.g. zh:12:s0@7")
    args = ap.parse_args()

    x = pd.read_csv(R / "xlmr_baseline/test_predictions.csv.gz")
    m = pd.read_csv(R / "mbert/preds_test.csv.gz")
    dall = x.merge(m[["id", "word_idx", "sw_prob", "sw_pred", "dur_pred"]], on=["id", "word_idx"],
                   suffixes=("_x", "_m"))
    words = {}
    with open(Path(args.data_root) / "labels/test_labels.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            words[r["id"]] = r
    summary, picks = {}, []
    if args.cases:
        for c in args.cases:
            cid, t = c.split("@")[0], int(c.split("@")[1])
            row = dall[(dall.id == cid) & (dall.word_idx == t)].iloc[0]
            picks.append((f"XLM-R {outcome(row.sw_true, row.sw_pred_x)} / mBERT {outcome(row.sw_true, row.sw_pred_m)}",
                          cid, t))
    else:
        d = dall[dall.pair == PAIR].copy()
        d["word"] = [words[i]["words"][w] for i, w in zip(d.id, d.word_idx)]
        d["n_words"] = d.id.map(lambda i: len(words[i]["words"]))
        w = d.word.str.lower()
        cats = {
            "A success at sentence boundary": d.word.str.endswith(SENT_END) & (d.sw_true == 1) & (d.sw_pred_x == 1),
            "B false alarm at sentence boundary": d.word.str.endswith(SENT_END) & (d.sw_true == 0) & (d.sw_pred_x == 1),
            "C missed switch after 'but'": (w.str.strip(",.") == "but") & (d.sw_true == 1) & (d.sw_pred_x == 0),
            "D missed short insertion after 'the'": (w == "the") & (d.sw_true == 1) & (d.dur_true == 0) & (d.sw_pred_x == 0),
        }
        for name, sel in cats.items():
            g = d[sel]
            summary[name] = {"n_positions": int(len(g)),
                             "mbert_same_decision": int((g.sw_pred_m == g.sw_pred_x).sum()),
                             "mbert_same_decision_rate": float((g.sw_pred_m == g.sw_pred_x).mean()) if len(g) else None,
                             "mean_p_xlmr": float(g.sw_prob_x.mean()) if len(g) else None,
                             "mean_p_mbert": float(g.sw_prob_m.mean()) if len(g) else None}
            if len(g):
                row = g.sort_values(["n_words", "id", "word_idx"]).iloc[0]
                picks.append((name, row.id, int(row.word_idx)))

    # error overlap per language pair of the cases (and over those pairs together)
    case_pairs = sorted({words[cid]["pair"] for _, cid, _ in picks})
    overlap = {}
    for name, sub in [(pr, dall[dall.pair == pr]) for pr in case_pairs] + \
                     [("all case pairs", dall[dall.pair.isin(case_pairs)])]:
        ex, em = sub.sw_pred_x != sub.sw_true, sub.sw_pred_m != sub.sw_true
        overlap[name] = {"positions": int(len(sub)), "xlmr_errors": int(ex.sum()), "mbert_errors": int(em.sum()),
                         "both_wrong": int((ex & em).sum()),
                         "share_of_xlmr_errors_also_mbert": float((ex & em).sum() / ex.sum()),
                         "share_of_mbert_errors_also_xlmr": float((ex & em).sum() / em.sum())}
    d = dall

    cases, md = [], ["# Qualitative cases (XLM-R vs mBERT)\n"]
    for name, cid, t in picks:
        r = words[cid]
        g = d[d.id == cid].set_index("word_idx")
        per_word = []
        for i, word in enumerate(r["words"]):
            row = g.loc[i] if i in g.index else None
            per_word.append({"word_idx": i, "word": word, "lang": r["lang"][i],
                             "sw_true": None if row is None else int(row.sw_true),
                             "p_xlmr": None if row is None else float(row.sw_prob_x),
                             "p_mbert": None if row is None else float(row.sw_prob_m)})
        c = {"category": name, "id": cid, "word_idx": t, "pair": r["pair"], "cs_type": r["cs_type"],
             "prefix": " ".join(r["words"][:t + 1]), "next_words": " ".join(r["words"][t + 1:t + 4]),
             "sw_true": int(g.loc[t].sw_true), "dur_true": int(g.loc[t].dur_true),
             "p_xlmr": float(g.loc[t].sw_prob_x), "p_mbert": float(g.loc[t].sw_prob_m),
             "dur_pred_xlmr": int(g.loc[t].dur_pred_x), "dur_pred_mbert": int(g.loc[t].dur_pred_m),
             "per_word": per_word}
        cases.append(c)
        md.append(f"## {name}: `{cid}` word {t}\n")
        md.append(f"prefix (visible): {c['prefix']}  \nunseen continuation: {c['next_words']} ...  \n"
                  f"true switch {c['sw_true']}, P(switch) XLM-R {c['p_xlmr']:.4f}, mBERT {c['p_mbert']:.4f}\n")
        md.append("| idx | word | lang | true sw | P XLM-R | P mBERT |\n|---|---|---|---|---|---|")
        for pw in per_word:
            mark = " **←t**" if pw["word_idx"] == t else ""
            fx = "" if pw["p_xlmr"] is None else f"{pw['p_xlmr']:.3f}"
            fm = "" if pw["p_mbert"] is None else f"{pw['p_mbert']:.3f}"
            md.append(f"| {pw['word_idx']} | {pw['word']}{mark} | {pw['lang']} | {pw['sw_true']} | {fx} | {fm} |")
        md.append("")
    out = {"auto_picked": not args.cases, "cases": cases, "category_summary": summary, "error_overlap": overlap}
    (R / "final").mkdir(exist_ok=True)
    json.dump(out, open(R / "final/qualitative.json", "w"), ensure_ascii=False, indent=2)
    if summary:
        md.append("## Category summary (all zh-en test positions in each category)\n")
        md.append("| category | n | mBERT same decision | mean P XLM-R | mean P mBERT |\n|---|---|---|---|---|")
        for k, v in summary.items():
            if v["n_positions"]:
                md.append(f"| {k} | {v['n_positions']} | {v['mbert_same_decision']} ({100*v['mbert_same_decision_rate']:.2f}%) "
                          f"| {v['mean_p_xlmr']:.4f} | {v['mean_p_mbert']:.4f} |")
    md.append("\n## Error overlap (all test positions of each pair)\n")
    md.append("| pair | positions | XLM-R errors | mBERT errors | both wrong | % of XLM-R errors | % of mBERT errors |")
    md.append("|---|---|---|---|---|---|---|")
    for k, v in overlap.items():
        md.append(f"| {k} | {v['positions']} | {v['xlmr_errors']} | {v['mbert_errors']} | {v['both_wrong']} | "
                  f"{100*v['share_of_xlmr_errors_also_mbert']:.2f} | {100*v['share_of_mbert_errors_also_xlmr']:.2f} |")
    open(R / "final/qualitative.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
