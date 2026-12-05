"""No-peek test on REAL test sentences with the TRAINED checkpoint.

For each sampled test window we pick a random scored word t, then
  (a) replace every sub-word after word t with random vocabulary ids, and
  (b) cut the input right after word t (prefix only, as in streaming),
and compare the softmax outputs (switch probability and the 3 duration
probabilities) at every position up to and including word t with the
original full-window run. With a working causal mask the differences are
float noise (fp32, CPU).

  python streaming/tests/test_nopeek_real.py --run runs/kaggle_weights/runs/mbert_multi \
      --data_root data/Shared_Phase1_Common12_v4 --n 1200
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load_windows  # noqa: E402
from model import CausalDualHead  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with best.pt and meta.json")
    ap.add_argument("--data_root", default="data/Shared_Phase1_Common12_v4")
    ap.add_argument("--n", type=int, default=1200, help="windows to test (spread evenly over the 12 pairs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write a JSON summary here")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    meta = json.load(open(Path(args.run) / "meta.json"))
    model = CausalDualHead(meta["model_name"])
    model.load_state_dict(torch.load(Path(args.run) / "best.pt", map_location="cpu"))
    model.eval()
    vocab = model.encoder.config.vocab_size

    rows = load_windows(args.data_root, meta["model"], "test", limit_per_pair=args.n // 12, seed=args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    worst = {"perturb_switch": 0.0, "perturb_duration": 0.0, "truncate_switch": 0.0, "truncate_duration": 0.0}
    n_pos = n_win = 0
    for r in rows:
        ids = torch.tensor([r["input_ids"]])
        scored = [i for i, y in enumerate(r["sw_labels"]) if y != -1]
        cut = rng.choice(scored[:-1]) if len(scored) > 1 else scored[0]  # last sub-word of word t
        if cut >= ids.shape[1] - 1:
            continue
        mask = torch.ones_like(ids)
        base_sw, base_dur = model(ids, mask)
        pert = ids.clone()
        pert[0, cut + 1:] = torch.randint(1000, vocab, (ids.shape[1] - cut - 1,), generator=gen)
        p_sw, p_dur = model(pert, mask)
        t_sw, t_dur = model(ids[:, :cut + 1], mask[:, :cut + 1])
        k = cut + 1

        def diff(a, b):
            return (a[0, :k].softmax(-1) - b[0, :k].softmax(-1)).abs().max().item()

        worst["perturb_switch"] = max(worst["perturb_switch"], diff(base_sw, p_sw))
        worst["perturb_duration"] = max(worst["perturb_duration"], diff(base_dur, p_dur))
        worst["truncate_switch"] = max(worst["truncate_switch"], diff(base_sw, t_sw))
        worst["truncate_duration"] = max(worst["truncate_duration"], diff(base_dur, t_dur))
        n_win += 1
        n_pos += sum(1 for i in scored if i <= cut)
    out = {"checkpoint": str(Path(args.run) / "best.pt"), "model": meta["model_name"], "n_windows": n_win,
           "n_pairs": len({r["pair"] for r in rows}), "n_scored_positions_checked": n_pos,
           "max_abs_prob_diff": worst, "device": "cpu", "dtype": "float32"}
    print(json.dumps(out, indent=2))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
    assert max(worst.values()) < 1e-4, "future tokens changed earlier outputs"
    print("no-peek test passed")


if __name__ == "__main__":
    main()
