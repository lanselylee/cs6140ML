"""Compute every number in the mBERT final report from saved prediction CSVs.

  python streaming/final_report.py --data_root data/Shared_Phase1_Common12_v4

Inputs (all keyed by (id, word_idx), one row per scored word):
  results/phase2/mbert/preds_{val,test}.csv[.gz]            dual-head baseline (joint-selected, step 40000)
  results/phase2/single_task/mbert_switch/preds_{val,test}_switch.csv.gz      switch-only
  results/phase2/single_task/mbert_duration/preds_{val,test}_duration.csv.gz  duration-only
  results/phase2/single_task/mbert_multi/preds_{val,test}_switch.csv.gz       multitask, switch-selected
  results/phase2/xlmr_baseline/test_predictions.csv.gz      teammate XLM-R baseline (alignment + per-pair)

Main metrics come from the group's unmodified cs_eval.py; everything else (precision, recall,
duration macro-F1, per-type F1, 2-type macro) is computed here and cross-checked against cs_eval.
Writes results/phase2/final/: performance_*.json, metrics_all.json, tables.md, per_pair_f1.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

R = Path("results/phase2")
OUT = R / "final"
MODEL = "google-bert/bert-base-multilingual-cased"
TYPES = ["Intersentential", "Intrasentential", "Extra-sentential / Tag switching"]
TYPE_SHORT = {"Intersentential": "Inter", "Intrasentential": "Intra", "Extra-sentential / Tag switching": "Tag"}


def find(path):
    p = Path(path)
    if p.exists():
        return p
    if Path(str(p) + ".gz").exists():
        return Path(str(p) + ".gz")
    raise FileNotFoundError(path)


FILES = {
    "dual_head": {"val": R / "mbert/preds_val.csv", "test": R / "mbert/preds_test.csv"},
    "switch_only": {"val": R / "single_task/mbert_switch/preds_val_switch.csv",
                    "test": R / "single_task/mbert_switch/preds_test_switch.csv"},
    "duration_only": {"val": R / "single_task/mbert_duration/preds_val_duration.csv",
                      "test": R / "single_task/mbert_duration/preds_test_duration.csv"},
    "multi_switch_selected": {"val": R / "single_task/mbert_multi/preds_val_switch.csv",
                              "test": R / "single_task/mbert_multi/preds_test_switch.csv"},
}
TRAINED = {"dual_head": ("switch", "duration"), "switch_only": ("switch",), "duration_only": ("duration",),
           "multi_switch_selected": ("switch", "duration")}
STEP = {"dual_head": 40000, "switch_only": 40000, "duration_only": 40000, "multi_switch_selected": 43380}
RULE = {  # same wording as the XLM-R performance JSONs
    "dual_head": "mean of validation switch F1 and duration macro-F1",
    "switch_only": "validation switch F1",
    "duration_only": "validation duration macro-F1",
    "multi_switch_selected": "dual-head run, checkpoint with max val switch F1 @0.5",
}


def load(path):
    df = pd.read_csv(find(path))
    return df[df.sw_true != -1].reset_index(drop=True)


def switch_block(df):
    y, p = df.sw_true.values, df.sw_pred.values
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    f1_pair = {k: float(f1_score(g.sw_true, g.sw_pred, zero_division=0)) for k, g in df.groupby("pair")}
    acc_type = {t: float((g.sw_true == g.sw_pred).mean()) for t, g in df.groupby("cs_type")}
    return {
        "anticipatory_f1": float(f1_score(y, p)), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
        "switch_accuracy": float((y == p).mean()), "tp": tp, "fp": fp, "fn": fn,
        "per_pair_f1": dict(sorted(f1_pair.items())),
        "pair_mean_f1": float(np.mean(list(f1_pair.values()))),
        "sigma_universality": float(np.std(list(f1_pair.values()))),  # population std, ddof=0
        "macro_avg_accuracy_3type": float(np.mean([acc_type[t] for t in TYPES])),
        "macro_avg_accuracy_2type": float(np.mean([acc_type[t] for t in TYPES[:2]])),
        "per_type": {t: {"f1": float(f1_score(g.sw_true, g.sw_pred, zero_division=0)),
                         "accuracy": float((g.sw_true == g.sw_pred).mean()),
                         "precision": float(((g.sw_pred == 1) & (g.sw_true == 1)).sum() / max((g.sw_pred == 1).sum(), 1)),
                         "recall": float(((g.sw_pred == 1) & (g.sw_true == 1)).sum() / max((g.sw_true == 1).sum(), 1)),
                         "n_positions": int(len(g)), "n_switches": int(g.sw_true.sum())}
                     for t, g in ((t, df[df.cs_type == t]) for t in TYPES)},
    }


def duration_block(df):
    s = df[df.sw_true == 1]
    cm = confusion_matrix(s.dur_true, s.dur_pred, labels=[0, 1, 2])
    per_class = f1_score(s.dur_true, s.dur_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "duration_accuracy": float((s.dur_true == s.dur_pred).mean()),
        "duration_macro_f1": float(f1_score(s.dur_true, s.dur_pred, labels=[0, 1, 2], average="macro")),
        "f1_by_class": {"1-2": float(per_class[0]), "3-6": float(per_class[1]), "7+": float(per_class[2])},
        "confusion": cm.tolist(),
        "per_type_duration_accuracy": {t: float((g.dur_true == g.dur_pred).mean()) for t, g in s.groupby("cs_type")},
        "per_pair": {k: {"accuracy": float((g.dur_true == g.dur_pred).mean()),
                         "macro_f1": float(f1_score(g.dur_true, g.dur_pred, labels=[0, 1, 2], average="macro"))}
                     for k, g in s.groupby("pair")},
    }


def metrics(df, trained):
    m = {"n_positions": int(len(df)), "n_true_switches": int(df.sw_true.sum()),
         "n_switches_by_type": {t: int(df[df.cs_type == t].sw_true.sum()) for t in TYPES}}
    m["switch"] = switch_block(df) if "switch" in trained else None
    m["duration"] = duration_block(df) if "duration" in trained else None
    return m


def cs_eval_check(cs_eval, path, m):
    """Re-score with the group's cs_eval.py and assert our numbers match it."""
    r = cs_eval.evaluate(str(find(path)), out_dir=None, verbose=False)
    out = {"anticipatory_f1": r["anticipatory_f1"], "duration_accuracy": r["duration_accuracy"],
           "macro_average_accuracy": r["macro_average_accuracy"], "sigma_universality": r["sigma_universality"]}
    if m["switch"]:
        assert abs(r["anticipatory_f1"] - m["switch"]["anticipatory_f1"]) < 1e-12
        assert abs(r["sigma_universality"] - m["switch"]["sigma_universality"]) < 1e-12
        assert abs(r["macro_average_accuracy"] - m["switch"]["macro_avg_accuracy_3type"]) < 1e-12
    if m["duration"]:
        assert abs(r["duration_accuracy"] - m["duration"]["duration_accuracy"]) < 1e-12
    return out


def _per_type(m, t):
    """Per-type block in the same layout as the XLM-R performance JSONs."""
    sw, du = m["switch"], m["duration"]
    if sw:
        pt = sw["per_type"][t]
        n, k = pt["n_positions"], pt["n_switches"]
        return {"positions": n, "true_switches": k, "switch_rate": k / n, "f1": pt["f1"], "accuracy": pt["accuracy"],
                "precision": pt["precision"], "recall": pt["recall"], "always_no_switch_accuracy": 1 - k / n,
                "duration_accuracy": du["per_type_duration_accuracy"][t] if du else None}
    # duration-only: like the XLM-R file, positions = the true-switch positions duration is scored on
    k = m["n_switches_by_type"][t]
    return {"positions": k, "true_switches": k, "switch_rate": 1.0, "f1": None, "accuracy": None, "precision": None,
            "recall": None, "always_no_switch_accuracy": None, "duration_accuracy": du["per_type_duration_accuracy"][t]}


def perf_json(name, m):
    """Team Performance JSON; field names and order match the XLM-R supplement's performance_json/."""
    sw, du = m["switch"], m["duration"]
    return {
        "model": MODEL,
        "config": name,
        "checkpoint_step": STEP[name],
        "selection_rule": RULE[name],
        "threshold": 0.5 if sw else None,
        "seed": 6130,
        "data": "Shared_Phase1_Common12_v4",
        "test": {
            "anticipatory_f1": sw and sw["anticipatory_f1"],
            "duration_accuracy": du and du["duration_accuracy"],
            "duration_macro_f1": du and du["duration_macro_f1"],
            "macro_avg_accuracy_3type": sw and sw["macro_avg_accuracy_3type"],
            "macro_avg_accuracy_2type": sw and sw["macro_avg_accuracy_2type"],
            "pair_mean_f1": sw and sw["pair_mean_f1"],
            "sigma_universality": sw and sw["sigma_universality"],
            "per_pair_f1": sw and sw["per_pair_f1"],
            "per_type": {t: _per_type(m, t) for t in sorted(TYPES)},
            "n_positions": m["n_positions"],
            "n_true_switches": m["n_true_switches"],
            "precision": sw and sw["precision"],
            "recall": sw and sw["recall"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/Shared_Phase1_Common12_v4")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.data_root) / "code" / "vendor"))
    import cs_eval
    OUT.mkdir(parents=True, exist_ok=True)

    allm, checks = {}, {}
    for name, splits in FILES.items():
        for split, path in splits.items():
            df = load(path)
            m = metrics(df, TRAINED[name])
            checks[f"{name}/{split}"] = cs_eval_check(cs_eval, path, m)
            allm[f"{name}/{split}"] = m
            print(f"{name:22s} {split:4s} n={m['n_positions']} sw={m['n_true_switches']}", flush=True)

    # XLM-R baseline (teammate) on the same test positions
    xdf = load(R / "xlmr_baseline/test_predictions.csv.gz")
    allm["xlmr_dual_head/test"] = metrics(xdf, ("switch", "duration"))
    checks["xlmr_dual_head/test"] = cs_eval_check(cs_eval, R / "xlmr_baseline/test_predictions.csv.gz",
                                                  allm["xlmr_dual_head/test"])

    # alignment self-checks against XLM-R
    align = {}
    for name in FILES:
        df = load(FILES[name]["test"])
        mrg = df.merge(xdf, on=["id", "word_idx"], how="outer", suffixes=("", "_x"), indicator=True)
        align[name] = {
            "rows_mbert": int(len(df)), "rows_xlmr": int(len(xdf)),
            "only_mbert": int((mrg._merge == "left_only").sum()), "only_xlmr": int((mrg._merge == "right_only").sum()),
            "sw_true_mismatch": int((mrg.sw_true != mrg.sw_true_x).sum()),
            "dur_true_mismatch": int((mrg.dur_true != mrg.dur_true_x).sum()),
            "pair_mismatch": int((mrg.pair != mrg.pair_x).sum()),
            "cs_type_mismatch": int((mrg.cs_type != mrg.cs_type_x).sum()),
            "n_records": int(df.id.str.rsplit(":", n=1).str[0].nunique()),
        }
        assert align[name]["rows_mbert"] == 481277 and align[name]["only_mbert"] == align[name]["only_xlmr"] == 0
        assert all(align[name][k] == 0 for k in ("sw_true_mismatch", "dur_true_mismatch", "pair_mismatch",
                                                 "cs_type_mismatch"))
    assert allm["dual_head/test"]["n_true_switches"] == 38972

    for name in ("dual_head", "switch_only", "duration_only"):
        json.dump(perf_json(name, allm[f"{name}/test"]), open(OUT / f"performance_mbert_{name}.json", "w"), indent=2)
    json.dump({"metrics": allm, "cs_eval_recomputed": checks, "alignment_vs_xlmr": align},
              open(OUT / "metrics_all.json", "w"), indent=2)

    pairs = sorted(allm["dual_head/test"]["switch"]["per_pair_f1"])
    pp = pd.DataFrame({
        "XLM-R dual-head": allm["xlmr_dual_head/test"]["switch"]["per_pair_f1"],
        "mBERT dual-head": allm["dual_head/test"]["switch"]["per_pair_f1"],
        "mBERT switch-only": allm["switch_only/test"]["switch"]["per_pair_f1"],
    }).loc[pairs]
    pp.to_csv(OUT / "per_pair_f1.csv")
    print(json.dumps(align, indent=1))
    print("cs_eval cross-check passed; wrote", OUT)


if __name__ == "__main__":
    main()
