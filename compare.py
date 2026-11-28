"""
Is model B really better than model A? Paired bootstrap over patients, on the same images.
Run evaluate.py for both models first (it saves the predictions this reads).

Usage: python compare.py --a image_only --b simple_fusion [--split val]
"""
import argparse
import numpy as np
from eval_stats import paired_bootstrap, METRICS, METRIC_LABELS


def load(model, split):
    d = np.load(f"outputs/{model}_{split}_probs.npz")
    return d["probs"], d["labels"], d["patient_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="baseline model")
    parser.add_argument("--b", required=True, help="model being tested against it")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    pa, ya, ga = load(args.a, args.split)
    pb, yb, gb = load(args.b, args.split)
    assert np.array_equal(ya, yb) and np.array_equal(ga, gb), "models were evaluated on different images"

    res = paired_bootstrap(ya, pa, pb, ga, args.n_boot)
    print(f"\nPaired comparison on {args.split}: {args.b} (B) minus {args.a} (A)")
    print(f"95% CI from {args.n_boot} bootstrap resamples over patients\n")
    for k in METRICS:
        r = res[k]
        verdict = ("CI includes 0 -> cannot tell the models apart"
                   if r["ci"][0] <= 0 <= r["ci"][1] else
                   ("B better" if r["diff"] > 0 else "A better"))
        print(f"{METRIC_LABELS[k]}")
        print(f"  A {r['a']:.3f}   B {r['b']:.3f}   diff {r['diff']:+.3f}   "
              f"95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]   P(B>A) {r['p_b_better']:.2f}")
        print(f"  -> {verdict}\n")


if __name__ == "__main__":
    main()
