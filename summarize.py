"""
One table for every run you have evaluated, grouped by model.

Reads the predictions that evaluate.py saved (outputs/<run_name>_<split>_probs.npz). Runs named
<model>_s<seed> (e.g. image_only_s1, image_only_s2) are grouped under <model> and shown as
mean +/- standard deviation across seeds; a single run is shown as a plain number.

Usage: python summarize.py [--split val|test]
"""
import argparse
import glob
import os
import re
import numpy as np
from eval_stats import metric_dict, METRICS, METRIC_LABELS


def group_name(run_name):
    return re.sub(r"_s\d+$", "", run_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    suffix = f"_{args.split}_probs.npz"
    files = sorted(glob.glob(os.path.join("outputs", f"*{suffix}")))
    if not files:
        print(f"No saved predictions for the {args.split} split. Run evaluate.py first.")
        return

    groups = {}
    for path in files:
        run = os.path.basename(path)[:-len(suffix)]
        d = np.load(path)
        groups.setdefault(group_name(run), []).append((run, metric_dict(d["labels"], d["probs"])))

    print(f"\nResults on the {args.split} set (point estimates; one run = one training run)\n")
    header = f"{'model':<22}{'runs':>5}" + "".join(f"{METRIC_LABELS[k].split(' (')[0]:>26}" for k in METRICS)
    print(header)
    print("-" * len(header))
    for model, runs in groups.items():
        cells = []
        for k in METRICS:
            vals = np.array([m[k] for _, m in runs])
            cells.append(f"{vals.mean():.3f}" + (f" +/- {vals.std(ddof=1):.3f}" if len(vals) > 1 else ""))
        print(f"{model:<22}{len(runs):>5}" + "".join(f"{c:>26}" for c in cells))

    print("\nIndividual runs:")
    for model, runs in groups.items():
        for run, m in runs:
            print(f"  {run:<26} macro-F1 {m['macro_f1']:.3f}   macro-AUC {m['macro_auc']:.3f}   "
                  f"any-DR AUC {m['any_dr_auc']:.3f}")
    print("\nNote: with 1 run per model, differences of a few hundredths are within run-to-run noise.")


if __name__ == "__main__":
    main()
