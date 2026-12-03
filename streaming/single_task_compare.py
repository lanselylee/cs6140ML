"""Single-task controls vs multitask (mBERT): does joint training help?

Compares, on the same test positions (keyed by id, word_idx):
  switch:   switch-only (best val switch F1)    vs multitask selected by best val switch F1
  duration: duration-only (best val dur mF1)    vs multitask selected by best val duration macro-F1
The originally reported multitask baseline (joint selection) is listed separately and
is not replaced. Untrained tasks are N/A. Threshold fixed at 0.5 for every model.

  python streaming/single_task_compare.py --multi runs/mbert_multi --switch runs/mbert_switch \
      --duration runs/mbert_duration --baseline results/phase2/mbert --out results/phase2/single_task
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DUR = ["1-2", "3-6", "7+"]


def load(path):
    df = pd.read_csv(path)
    df = df[df["sw_true"] != -1]
    return df.sort_values(["id", "word_idx"]).reset_index(drop=True)


def f1(t, p):
    tp = int(((p == 1) & (t == 1)).sum()); fp = int(((p == 1) & (t == 0)).sum()); fn = int(((p == 0) & (t == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn


def switch_metrics(df):
    f, tp, fp, fn = f1(df.sw_true.values, df.sw_pred.values)
    by_pair = {p: f1(g.sw_true.values, g.sw_pred.values)[0] for p, g in df.groupby("pair")}
    v = np.array(list(by_pair.values()))
    return dict(switch_f1=f, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                accuracy=float((df.sw_true == df.sw_pred).mean()), tp=tp, false_positives=fp,
                false_negatives=fn, pair_mean_f1=float(v.mean()), sigma_universality=float(v.std(ddof=0)),
                f1_by_pair=by_pair)


def duration_metrics(df):
    s = df[df.sw_true == 1]
    t, p = s.dur_true.values.astype(int), s.dur_pred.values.astype(int)
    per_class = {DUR[c]: f1((t == c).astype(int), (p == c).astype(int))[0] for c in range(3)}
    conf = pd.crosstab(pd.Series(t, name="true"), pd.Series(p, name="pred")).reindex(
        index=range(3), columns=range(3), fill_value=0)
    by_pair = {}
    for pr, g in s.groupby("pair"):
        gt, gp = g.dur_true.values.astype(int), g.dur_pred.values.astype(int)
        by_pair[pr] = dict(n=len(g), accuracy=float((gt == gp).mean()),
                           macro_f1=float(np.mean([f1((gt == c).astype(int), (gp == c).astype(int))[0]
                                                   for c in range(3)])))
    return dict(duration_accuracy=float((t == p).mean()), duration_macro_f1=float(np.mean(list(per_class.values()))),
                n_switches=int(len(s)), f1_by_class=per_class,
                confusion=[[int(x) for x in row] for row in conf.values], by_pair=by_pair)


def step_of(run, rule):
    meta = json.load(open(Path(run) / "meta.json"))
    sel = meta.get("selected", {}).get(rule)
    return (sel["step"], sel["val"]) if sel else (meta["best_step"], meta["best_val"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi", required=True, help="multitask rerun dir (preds_test_switch.csv, preds_test_duration.csv)")
    ap.add_argument("--switch", required=True, help="switch-only run dir")
    ap.add_argument("--duration", required=True, help="duration-only run dir")
    ap.add_argument("--baseline", help="originally reported multitask run dir (preds_test.csv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    runs = {  # name -> (run dir, rule, preds file, trained tasks)
        "switch-only": (a.switch, "switch", "preds_test_switch.csv", ["switch"]),
        "multitask (switch-selected)": (a.multi, "switch", "preds_test_switch.csv", ["switch", "duration"]),
        "duration-only": (a.duration, "duration", "preds_test_duration.csv", ["duration"]),
        "multitask (duration-selected)": (a.multi, "duration", "preds_test_duration.csv", ["switch", "duration"]),
        "multitask rerun (joint-selected)": (a.multi, "joint", "preds_test.csv", ["switch", "duration"]),
    }
    if a.baseline:
        runs["multitask reported baseline (joint-selected)"] = (a.baseline, "joint", "preds_test.csv", ["switch", "duration"])

    res, keys = {}, None
    for name, (run, rule, fname, tasks) in runs.items():
        df = load(Path(run) / fname)
        k = list(zip(df.id, df.word_idx))
        assert keys is None or k == keys, f"{name}: positions differ from the other models"
        keys = k
        assert (df.groupby("id").size() > 0).all()
        step, val = step_of(run, rule)
        r = dict(run=str(run), selection_rule=rule, selected_step=step,
                 val_switch_f1=val["switch_f1"] if "switch" in tasks else None,
                 val_duration_macro_f1=val["duration_macro_f1"] if "duration" in tasks else None,
                 val_duration_acc=val["duration_acc"] if "duration" in tasks else None)
        r["switch"] = switch_metrics(df) if "switch" in tasks else "N/A"
        r["duration"] = duration_metrics(df) if "duration" in tasks else "N/A"
        res[name] = r
    json.dump(res, open(out / "single_task_metrics.json", "w"), indent=2)

    def pp(x):
        return "N/A" if x is None else f"{100 * x:.2f}"

    L = ["# mBERT single-task controls vs multitask (test, 481,277 positions, threshold 0.5)", "",
         "Each model starts from pretrained `bert-base-multilingual-cased`, same data / split / "
         "hyper-parameters / 3-epoch budget / seed 6130. Inactive head frozen and out of the loss. "
         "Checkpoints chosen on validation only. Single seed: differences are not significance tests.", "",
         "## Switch prediction", "",
         "| Model | sel. step | val F1 | test F1 | P | R | FP | FN | pair mean | σ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        s = r["switch"]
        if s == "N/A":
            L.append(f"| {n} | {r['selected_step']} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"); continue
        L.append(f"| {n} | {r['selected_step']} | {pp(r['val_switch_f1'])} | {pp(s['switch_f1'])} | {pp(s['precision'])} | "
                 f"{pp(s['recall'])} | {s['false_positives']:,} | {s['false_negatives']:,} | {pp(s['pair_mean_f1'])} | "
                 f"{pp(s['sigma_universality'])} |")
    L += ["", "## Duration prediction (at all true switches, independent of switch predictions)", "",
          "| Model | sel. step | val mF1 | test acc | test macro-F1 | F1 1-2 | F1 3-6 | F1 7+ |", "|---|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        d = r["duration"]
        if d == "N/A":
            L.append(f"| {n} | {r['selected_step']} | N/A | N/A | N/A | N/A | N/A | N/A |"); continue
        c = d["f1_by_class"]
        L.append(f"| {n} | {r['selected_step']} | {pp(r['val_duration_macro_f1'])} | {pp(d['duration_accuracy'])} | "
                 f"{pp(d['duration_macro_f1'])} | {pp(c['1-2'])} | {pp(c['3-6'])} | {pp(c['7+'])} |")

    so, ms = res["switch-only"]["switch"], res["multitask (switch-selected)"]["switch"]
    do, md = res["duration-only"]["duration"], res["multitask (duration-selected)"]["duration"]
    L += ["", "## Matched comparisons (multitask minus single-task, percentage points)", "",
          f"- Switch F1: {100 * (ms['switch_f1'] - so['switch_f1']):+.2f} pp "
          f"(multitask {pp(ms['switch_f1'])} vs switch-only {pp(so['switch_f1'])})",
          f"- Duration accuracy: {100 * (md['duration_accuracy'] - do['duration_accuracy']):+.2f} pp; "
          f"duration macro-F1: {100 * (md['duration_macro_f1'] - do['duration_macro_f1']):+.2f} pp", "",
          "## Per-pair switch F1", "", "| Pair | switch-only | multitask (switch-sel.) | Δ |", "|---|---|---|---|"]
    for p in so["f1_by_pair"]:
        L.append(f"| {p} | {pp(so['f1_by_pair'][p])} | {pp(ms['f1_by_pair'][p])} | "
                 f"{100 * (ms['f1_by_pair'][p] - so['f1_by_pair'][p]):+.2f} |")
    L += ["", "## Per-pair duration (accuracy / macro-F1)", "",
          "| Pair | n switches | duration-only | multitask (dur.-sel.) |", "|---|---|---|---|"]
    for p in do["by_pair"]:
        x, y = do["by_pair"][p], md["by_pair"][p]
        L.append(f"| {p} | {x['n']:,} | {pp(x['accuracy'])} / {pp(x['macro_f1'])} | {pp(y['accuracy'])} / {pp(y['macro_f1'])} |")
    L += ["", "## Duration confusion matrices (rows = true 1-2 / 3-6 / 7+, cols = predicted)", ""]
    for n in ("duration-only", "multitask (duration-selected)"):
        L.append(f"- {n}: {res[n]['duration']['confusion']}")
    (out / "single_task_comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
