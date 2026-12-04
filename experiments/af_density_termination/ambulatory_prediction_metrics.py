"""Censoring-weighted scores for the ambulatory one-hour predictions."""
import numpy as np

EXTRA = (
    "log_loss", "ap_termination", "ap_persistence", "abs_calibration_error",
    "ece_5", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
    "ppv", "npv", "mcc",
)
METRICS = ("auc", "brier", *EXTRA)
LOWER = {"brier", "log_loss", "abs_calibration_error", "ece_5"}
DEFINITIONS = {
    "auc": "Area under the ROC curve",
    "brier": "Weighted squared probability error divided by episode count",
    "log_loss": "Weighted binary cross-entropy divided by episode count",
    "ap_termination": "Average precision for termination",
    "ap_persistence": "Average precision for persistence",
    "abs_calibration_error": "Absolute gap between mean predicted and observed risk",
    "ece_5": "Weighted mean absolute calibration gap across five equal-width probability bins",
    "accuracy": "Accuracy at probability 0.50",
    "balanced_accuracy": "Mean of sensitivity and specificity at 0.50",
    "sensitivity": "Termination sensitivity at 0.50",
    "specificity": "Persistence specificity at 0.50",
    "ppv": "Positive predictive value at 0.50",
    "npv": "Negative predictive value at 0.50",
    "mcc": "Matthews correlation coefficient at 0.50",
}


def prediction_metrics(y, risk, weight):
    """Return point scores in METRICS order; undefined threshold scores are NaN."""
    use = weight > 0
    y, probability, w = y[use].astype(int), risk[use], weight[use]
    total = w.sum()
    cases = np.dot(w, y)
    controls = np.dot(w, 1-y)
    if min(cases, controls) <= 0:
        return np.full(len(METRICS), np.nan)

    order = np.argsort(probability)
    bins = np.r_[0, np.flatnonzero(np.diff(probability[order])) + 1]
    events = np.add.reduceat((w * y)[order], bins)
    non_events = np.add.reduceat((w * (1-y))[order], bins)
    auc = np.dot(events, np.cumsum(non_events) - .5 * non_events) / (cases * controls)

    def ap(case_weights, control_weights):
        true_pos = np.cumsum(case_weights)
        return np.dot(case_weights, true_pos / (true_pos + np.cumsum(control_weights))) / true_pos[-1]

    error = probability - y
    p = np.clip(probability, 1e-15, 1-1e-15)
    prediction = probability >= .5
    tp = np.dot(w, prediction * y)
    fp = np.dot(w, prediction * (1-y))
    tn = np.dot(w, (~prediction) * (1-y))
    predicted_positive = np.dot(w, prediction)
    predicted_negative = np.dot(w, ~prediction)
    sensitivity, specificity = tp / cases, tn / controls
    denominator = np.sqrt(predicted_positive * cases * predicted_negative * controls)
    cal_bins = np.minimum((5 * probability).astype(int), 4)
    return np.array([
        auc, np.dot(w, error**2) / len(weight),
        -np.dot(w, y * np.log(p) + (1-y) * np.log1p(-p)) / len(weight),
        ap(events[::-1], non_events[::-1]), ap(non_events, events),
        abs(np.dot(w, error) / total),
        np.abs(np.bincount(cal_bins, weights=w * error)).sum() / total,
        (tp+tn)/total, (sensitivity+specificity)/2, sensitivity, specificity,
        tp/predicted_positive if predicted_positive > 0 else np.nan,
        tn/predicted_negative if predicted_negative > 0 else np.nan,
        (tp*controls-fp*cases)/denominator if denominator > 0 else np.nan,
    ])


def metric_rows(base, model, samples):
    """Summarize aligned paired differences, leaving unsupported intervals blank."""
    for j, metric in enumerate(METRICS):
        draws = np.asarray(samples)[:, j]
        valid = draws[np.isfinite(draws)]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) >= .9 * len(draws) else (np.nan, np.nan)
        yield dict(metric=metric, base_value=base[j], model_value=model[j],
                   difference=model[j] - base[j], ci_lo=lo, ci_hi=hi,
                   valid_draws=len(valid), paired_draws=len(draws))
