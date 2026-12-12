"""Fixed patient-level leave-one-out predictions and grouped refit bootstrap."""
import numpy as np


def carry_forward(burden):
    burden = np.asarray(burden, dtype=float)
    if not np.isfinite(burden).all() or np.any((burden < 0) | (burden > 1)):
        raise ValueError("Burden must be finite and within [0, 1]")
    return 100 * burden


def predict_fold(X, y, patient_ids, held_out, multiplicity=None):
    X, y, patient_ids = np.asarray(X, float), np.asarray(y, float), np.asarray(patient_ids)
    if len(X) != len(y) or len(y) != len(patient_ids):
        raise ValueError("Patient, feature and outcome dimensions must agree")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Prediction features and outcomes must be finite")
    held = patient_ids == held_out
    train = ~held
    if not held.any():
        raise ValueError("Held-out patient absent")
    w = np.ones(len(y)) if multiplicity is None else np.asarray(multiplicity, float)
    train &= w > 0
    if np.linalg.matrix_rank(X[train] * np.sqrt(w[train, None])) < X.shape[1]:
        raise ValueError("Training design is rank-deficient")
    beta = np.linalg.lstsq(X[train] * np.sqrt(w[train, None]),
                           y[train] * np.sqrt(w[train]), rcond=None)[0]
    return X[held] @ beta


def lopo(X, y, patient_ids, clip=True):
    patient_ids = np.asarray(patient_ids)
    if len(patient_ids) < 25:
        raise ValueError("LOPO requires at least 25 patients")
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("LOPO requires one row per patient")
    predictions = np.empty(len(patient_ids))
    for i, patient in enumerate(patient_ids):
        predictions[i] = predict_fold(X, y, patient_ids, patient)[0]
    return np.clip(predictions, 0, 100) if clip else predictions


def grouped_bootstrap_delta(X_base, X_full, y, patient_ids, draws, seed):
    patient_ids = np.asarray(patient_ids)
    X_base, X_full, y = np.asarray(X_base, float), np.asarray(X_full, float), np.asarray(y, float)
    if y.ndim != 1 or X_base.ndim != 2 or X_full.ndim != 2 or any(
        len(x) != len(patient_ids) for x in (X_base, X_full, y)
    ):
        raise ValueError("Paired prediction inputs must share the same patient rows")
    if not all(np.isfinite(x).all() for x in (X_base, X_full, y)):
        raise ValueError("Paired prediction inputs must be finite")
    if len(patient_ids) < 25:
        raise ValueError("Prediction requires at least 25 patients")
    if len(np.unique(patient_ids)) != len(patient_ids):
        raise ValueError("Expected one row per patient")
    rng = np.random.default_rng(seed)
    result, failed = [], 0
    for _ in range(draws):
        counts = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        loss_base, loss_full, weights = [], [], []
        try:
            for index in np.flatnonzero(counts):
                p = patient_ids[index]
                a = predict_fold(X_base, y, patient_ids, p, counts)[0]
                b = predict_fold(X_full, y, patient_ids, p, counts)[0]
                loss_base.append(abs(np.clip(a, 0, 100) - y[index]))
                loss_full.append(abs(np.clip(b, 0, 100) - y[index]))
                weights.append(counts[index])
            result.append(np.average(np.array(loss_full) - loss_base, weights=weights))
        except (ValueError, np.linalg.LinAlgError):
            failed += 1
    if failed / draws > .05:
        return None, failed
    return np.quantile(result, [.025, .975]), failed
