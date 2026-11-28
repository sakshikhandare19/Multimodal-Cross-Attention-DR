"""
Metrics and patient-level bootstrap utilities.

Why bootstrap over PATIENTS: each patient contributes ~2 images (left/right eye) that are not
independent, so we resample whole patients, not single images.
No torch needed here, so this can be tested anywhere.
"""
import numpy as np
from sklearn.metrics import (f1_score, roc_auc_score,
                             classification_report, confusion_matrix)

METRICS = ["macro_f1", "macro_auc", "any_dr_auc"]
METRIC_LABELS = {
    "macro_f1": "macro-F1",
    "macro_auc": "macro ROC-AUC (one-vs-rest)",
    "any_dr_auc": "any-DR ROC-AUC (grade 0 vs 1-4)",
}


def macro_ovr_auc(y, probs):
    aucs = []
    for c in range(probs.shape[1]):
        pos = (y == c)
        if 0 < pos.sum() < len(y):
            aucs.append(roc_auc_score(pos, probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def any_dr_auc(y, probs):
    pos = (y > 0)
    if 0 < pos.sum() < len(y):
        return float(roc_auc_score(pos, 1.0 - probs[:, 0]))
    return float("nan")


def metric_dict(y, probs):
    pred = probs.argmax(1)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "macro_auc": macro_ovr_auc(y, probs),
        "any_dr_auc": any_dr_auc(y, probs),
    }


def _resamples(groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    idx_by_patient = [np.where(inverse == i)[0] for i in range(len(uniq))]
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([idx_by_patient[i] for i in draw])


def bootstrap_ci(y, probs, groups, n_boot=1000, seed=0):
    samples = {k: [] for k in METRICS}
    for idx in _resamples(groups, n_boot, seed):
        m = metric_dict(y[idx], probs[idx])
        for k in METRICS:
            samples[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
            for k, v in samples.items()}


def paired_bootstrap(y, probs_a, probs_b, groups, n_boot=1000, seed=0):
    """Difference B - A, resampling the SAME patients for both models."""
    diffs = {k: [] for k in METRICS}
    for idx in _resamples(groups, n_boot, seed):
        ma = metric_dict(y[idx], probs_a[idx])
        mb = metric_dict(y[idx], probs_b[idx])
        for k in METRICS:
            diffs[k].append(mb[k] - ma[k])
    out = {}
    obs_a, obs_b = metric_dict(y, probs_a), metric_dict(y, probs_b)
    for k in METRICS:
        d = np.array(diffs[k])
        out[k] = {
            "a": obs_a[k], "b": obs_b[k], "diff": obs_b[k] - obs_a[k],
            "ci": (float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))),
            "p_b_better": float(np.nanmean(d > 0)),
        }
    return out


def report(y, probs, groups, n_classes=5, n_boot=1000):
    pred = probs.argmax(1)

    print("Prediction distribution (how often each class was predicted):")
    for c in range(n_classes):
        print(f"  Class {c}: predicted {int((pred == c).sum())} times, "
              f"actually occurred {int((y == c).sum())} times")

    print("\nClassification report:")
    print(classification_report(y, pred, labels=list(range(n_classes)), zero_division=0))

    print("Confusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y, pred, labels=list(range(n_classes))))

    point = metric_dict(y, probs)
    ci = bootstrap_ci(y, probs, groups, n_boot)
    print(f"\nOverall metrics (95% CI from {n_boot} bootstrap resamples over patients):")
    for k in METRICS:
        print(f"  {METRIC_LABELS[k]:34s} {point[k]:.3f}   [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")

    has_dr, flagged = (y > 0), (pred > 0)
    caught, total_dr = int((has_dr & flagged).sum()), int(has_dr.sum())
    false_alarms, total_normal = int((~has_dr & flagged).sum()), int((~has_dr).sum())
    print("\nScreening view (any DR vs none):")
    print(f"  DR images flagged:      {caught} of {total_dr}  (sensitivity {caught / max(total_dr, 1):.2f})")
    print(f"  Normal images flagged:  {false_alarms} of {total_normal}  "
          f"(false-alarm rate {false_alarms / max(total_normal, 1):.3f})")
