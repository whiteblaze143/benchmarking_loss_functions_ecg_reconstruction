"""Exploratory six-hour pre-onset density specificity with constrained surrogates."""
from __future__ import annotations

from pathlib import Path
import sys
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
HISTORY_SEC = 6 * 3600.0
N_SURROGATES = 250
SEED = 20261220


def density(spans, duration):
    from density_fast import exact_density
    return float(exact_density(spans, duration)) if 0 < sum(b-a for a,b in spans) < duration else np.nan


def random_gaps(lengths, available, rng):
    """Place fixed-duration episodes using a declared symmetric Dirichlet gap model."""
    lengths = list(map(float, lengths))
    if not lengths:
        return []
    slack = float(available - sum(lengths))
    if slack < -1e-8:
        raise ValueError("Episode durations exceed available time")
    order = rng.permutation(len(lengths))
    ordered = [lengths[i] for i in order]
    gaps = rng.dirichlet(np.ones(len(ordered) + 1)) * max(slack, 0.0)
    result, cursor = [], float(gaps[0])
    for i, length in enumerate(ordered):
        result.append((cursor, cursor + length))
        cursor += length + float(gaps[i + 1])
    return result


def constrained_surrogate(lengths, duration, rng, *, anchor_previous=False,
                          previous_start=None, preserve_left_edge_af=False):
    """Preserve episode lengths/count; optionally anchor prior event and left edge."""
    lengths = list(map(float, lengths))
    if not lengths or sum(lengths) >= duration:
        raise ValueError("Need at least one AF episode and a non-AF interval")
    if not anchor_previous:
        placed = random_gaps(lengths, duration, rng)
        if preserve_left_edge_af and placed[0][0] > 1e-8:
            first = lengths[0]
            rest = random_gaps(lengths[1:], duration - first, rng)
            placed = [(0.0, first)] + [(a + first, b + first) for a, b in rest]
        return sorted(placed)

    if previous_start is None or previous_start <= 0 or previous_start >= duration:
        raise ValueError("Anchored previous-episode start must be inside the history")
    previous_length = lengths[-1]
    if previous_start + previous_length >= duration:
        raise ValueError("Anchored episode leaves no recovery interval")
    earlier = lengths[:-1]
    room = previous_start
    if sum(earlier) > room + 1e-8:
        raise ValueError("Earlier episodes do not fit before the anchor")
    if preserve_left_edge_af and earlier:
        first = earlier.pop(0)
        if sum(earlier) > room - first + 1e-8:
            raise ValueError("Earlier episodes do not fit with the left edge anchored")
        placed_earlier = [(0.0, first)]
        if earlier:
            rest = random_gaps(earlier, room - first, rng)
            placed_earlier.extend((a + first, b + first) for a, b in rest)
    else:
        placed_earlier = random_gaps(earlier, room, rng)
    return sorted(placed_earlier + [(previous_start, previous_start + previous_length)])


def contiguous_af_runs(frame, start, end):
    spans = []
    for row in frame.itertuples(index=False):
        a, b = max(start, float(row.start_sec)), min(end, float(row.end_sec))
        if b <= a or row.rhythm != "AF":
            continue
        if spans and abs(spans[-1][1] - a) < 1e-6:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return [(a - start, b - start) for a, b in spans]


def immediate_nonaf_successor(group, last_af_index, offset):
    """Return true only when the next sorted interval is adjacent non-AF."""
    next_index = last_af_index + 1
    if next_index >= len(group):
        return False
    next_row = group.iloc[next_index]
    return (next_row.rhythm == "nonAF"
            and abs(float(next_row.start_sec) - float(offset)) <= 1e-6)


def event_rows():
    data = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    rows = []
    for patient, group in data.groupby("patient", sort=True):
        g = group.reset_index(drop=True)
        runs = []
        for row_index, row in enumerate(g.itertuples(index=False)):
            if row.rhythm == "AF":
                if runs and abs(runs[-1][1] - float(row.start_sec)) < 1e-6:
                    runs[-1] = (runs[-1][0], float(row.end_sec), row_index)
                else:
                    runs.append((float(row.start_sec), float(row.end_sec), row_index))
        for onset, offset, last_af_index in runs:
            # Only observed AF episodes followed immediately by annotated non-AF
            # contribute an uncensored persistence duration.
            if not immediate_nonaf_successor(g, last_af_index, offset):
                continue
            start = onset - HISTORY_SEC
            if start < float(g.start_sec.iloc[0]) - 1e-8:
                continue
            history = g[(g.start_sec < onset) & (g.end_sec > start)]
            known_duration = sum(max(0.0, min(onset, r.end_sec) - max(start, r.start_sec))
                                 for r in history.itertuples(index=False) if r.rhythm != "unknown")
            if known_duration < HISTORY_SEC - 1e-6:
                continue
            episodes = contiguous_af_runs(history, start, onset)
            if len(episodes) < 2:
                continue
            lengths = [b - a for a, b in episodes]
            previous_start, previous_end = episodes[-1]
            recovery = HISTORY_SEC - previous_end
            d_obs = density(episodes, HISTORY_SEC)
            if not np.isfinite(d_obs):
                continue
            rows.append({
                "patient": str(patient), "target_onset_sec": onset,
                "target_duration_sec": offset-onset, "log_target_duration": np.log(offset-onset),
                "burden": sum(lengths)/HISTORY_SEC, "episode_count": len(lengths),
                "longest_share": max(lengths)/sum(lengths),
                "previous_episode_duration_sec": lengths[-1], "recovery_interval_sec": recovery,
                "observed_density": d_obs, "episode_lengths": lengths,
                "previous_start_sec": previous_start,
                "left_edge_af": bool(episodes[0][0] <= 1e-8),
            })
    return pd.DataFrame(rows)


def add_surrogates(frame):
    rng = np.random.default_rng(SEED)
    result = frame.copy()
    means, sds, edge_means, edge_sds, anchored_means, anchored_sds = [], [], [], [], [], []
    feasible_edge, feasible_anchor = [], []
    for row in result.itertuples(index=False):
        lengths = row.episode_lengths
        primary = [density(constrained_surrogate(lengths, HISTORY_SEC, rng), HISTORY_SEC)
                   for _ in range(N_SURROGATES)]
        edge, anchored = [], []
        for _ in range(N_SURROGATES):
            try:
                edge.append(density(constrained_surrogate(lengths, HISTORY_SEC, rng,
                    preserve_left_edge_af=row.left_edge_af), HISTORY_SEC))
            except ValueError:
                pass
            try:
                anchored.append(density(constrained_surrogate(lengths, HISTORY_SEC, rng,
                    anchor_previous=True, previous_start=row.previous_start_sec,
                    preserve_left_edge_af=row.left_edge_af), HISTORY_SEC))
            except ValueError:
                pass
        means.append(float(np.nanmean(primary))); sds.append(float(np.nanstd(primary, ddof=1)))
        edge_means.append(float(np.nanmean(edge)) if edge else np.nan)
        edge_sds.append(float(np.nanstd(edge, ddof=1)) if len(edge)>1 else np.nan)
        anchored_means.append(float(np.nanmean(anchored)) if anchored else np.nan)
        anchored_sds.append(float(np.nanstd(anchored, ddof=1)) if len(anchored)>1 else np.nan)
        feasible_edge.append(len(edge)); feasible_anchor.append(len(anchored))
    result["surrogate_mean_density"] = means
    result["surrogate_sd_density"] = sds
    result["surrogate_residual"] = result.observed_density - result.surrogate_mean_density
    result["surrogate_z"] = result.surrogate_residual / result.surrogate_sd_density.replace(0, np.nan)
    result["edge_surrogate_mean_density"] = edge_means
    result["edge_surrogate_sd_density"] = edge_sds
    result["anchored_surrogate_mean_density"] = anchored_means
    result["anchored_surrogate_sd_density"] = anchored_sds
    result["n_edge_surrogates"] = feasible_edge
    result["n_anchored_surrogates"] = feasible_anchor
    return result


def cv_patient_errors(frame, features):
    x = frame[features].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(float)
    y = frame.log_target_duration.to_numpy(float)
    groups = frame.patient.to_numpy()
    pred = np.full(len(frame), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x[train], y[train])
        pred[test] = model.predict(x[test])
    per_patient = pd.DataFrame({"patient": groups, "y": y, "pred": pred})
    per_patient = per_patient.groupby("patient").apply(
        lambda z: np.sqrt(np.mean((z.y-z.pred)**2)), include_groups=False)
    return per_patient


def paired_bootstrap_ci(difference, seed):
    values = np.asarray(difference, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.asarray([np.mean(values[rng.integers(0, len(values), len(values))])
                        for _ in range(5000)])
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    private_path = PRIVATE / "conditional_surrogate_event_rows_private_v2.parquet"
    if args.summarize_only:
        scored = pd.read_parquet(private_path)
    else:
        events = event_rows()
        if events.empty:
            raise RuntimeError("No fully observed eligible histories")
        scored = add_surrogates(events)
        PRIVATE.mkdir(parents=True, exist_ok=True)
        scored.to_parquet(private_path, index=False)
    scored["edge_surrogate_z"] = ((scored.observed_density - scored.edge_surrogate_mean_density)
                                  / scored.edge_surrogate_sd_density.replace(0, np.nan))
    scored["anchored_surrogate_z"] = ((scored.observed_density - scored.anchored_surrogate_mean_density)
                                      / scored.anchored_surrogate_sd_density.replace(0, np.nan))
    scored["burden_sq"] = scored.burden ** 2
    scored["burden_cube"] = scored.burden ** 3

    # Compare observed density with each declared surrogate reference using
    # patients, not repeated histories, as the resampling unit.
    null_specs = {
        "primary": ("surrogate_residual", "surrogate_z"),
        "left_edge_preserved": (
            "edge_surrogate_residual", "edge_surrogate_z"),
        "previous_episode_anchored": (
            "anchored_surrogate_residual", "anchored_surrogate_z"),
    }
    scored["edge_surrogate_residual"] = (
        scored.observed_density - scored.edge_surrogate_mean_density)
    scored["anchored_surrogate_residual"] = (
        scored.observed_density - scored.anchored_surrogate_mean_density)
    null_rows = []
    rng = np.random.default_rng(SEED + 202)
    for name, (residual_col, z_col) in null_specs.items():
        valid = scored.dropna(subset=[residual_col, z_col])
        patient = valid.groupby("patient")[[residual_col, z_col]].mean()
        n = len(patient)
        if n == 0:
            continue
        for measure in (residual_col, z_col):
            values = patient[measure].to_numpy(float)
            draws = np.mean(values[rng.integers(0, n, size=(5000, n))], axis=1)
            null_rows.append({
                "surrogate": name,
                "n_events": int(valid[measure].notna().sum()),
                "n_patients": n,
                "measure": measure,
                "mean_patient_value": float(values.mean()),
                "ci_low": float(np.quantile(draws, .025)),
                "ci_high": float(np.quantile(draws, .975)),
                "patients_with_positive_mean": int((values > 0).sum()),
                "patients_with_negative_mean": int((values < 0).sum()),
            })
    null_summary = pd.DataFrame(null_rows)
    scored["density_x_burden"] = scored.observed_density * scored.burden
    scored["surrogate_z_x_burden"] = scored.surrogate_z * scored.burden
    base = ["burden", "episode_count", "longest_share", "previous_episode_duration_sec", "recovery_interval_sec"]
    metrics = []
    patient_errors = {}
    for name, features in [("conventional_history", base),
                           ("history_plus_density", base + ["observed_density"]),
                           ("history_plus_surrogate_z", base + ["surrogate_z"]),
                           ("history_plus_edge_state_z", base + ["edge_surrogate_z"]),
                           ("history_plus_previous_episode_gap_z", base + ["anchored_surrogate_z"]),
                           ("flexible_burden_history", base + ["burden_sq", "burden_cube"]),
                           ("flexible_burden_plus_density_interaction", base + ["burden_sq", "burden_cube", "observed_density", "density_x_burden"]),
                           ("flexible_burden_plus_surrogate_interaction", base + ["burden_sq", "burden_cube", "surrogate_z", "surrogate_z_x_burden"])]:
        subset = scored.dropna(subset=features + ["log_target_duration"])
        errors = cv_patient_errors(subset, features) if subset.patient.nunique() >= 5 else pd.Series(dtype=float)
        patient_errors[name] = errors
        metrics.append({"model": name, "n_events": len(subset), "n_patients": int(subset.patient.nunique()),
                        "patient_macro_cv_rmse_log_duration": float(errors.mean()) if len(errors) else np.nan})
    base_errors = patient_errors["conventional_history"]
    for row in metrics:
        name = row["model"]
        if name == "conventional_history" or len(patient_errors[name]) == 0:
            row["delta_rmse_vs_conventional"] = 0.0 if name == "conventional_history" else np.nan
            row["delta_rmse_ci_low"] = row["delta_rmse_ci_high"] = np.nan
            continue
        shared = base_errors.index.intersection(patient_errors[name].index)
        diff = (patient_errors[name].loc[shared] - base_errors.loc[shared]).to_numpy()
        row["delta_rmse_vs_conventional"] = float(np.mean(diff))
        row["delta_rmse_ci_low"], row["delta_rmse_ci_high"] = paired_bootstrap_ci(diff, SEED + len(name))
        row["n_patients_in_paired_bootstrap"] = len(diff)
    flex_base = patient_errors["flexible_burden_history"]
    for row in metrics:
        name = row["model"]
        if not name.startswith("flexible_burden_plus_") or len(patient_errors[name]) == 0:
            continue
        shared = flex_base.index.intersection(patient_errors[name].index)
        diff = (patient_errors[name].loc[shared] - flex_base.loc[shared]).to_numpy()
        row["delta_rmse_vs_flexible_burden"] = float(np.mean(diff))
        row["delta_flexible_ci_low"], row["delta_flexible_ci_high"] = paired_bootstrap_ci(diff, SEED + len(name) + 100)
        row["n_patients_flexible_paired_bootstrap"] = len(diff)
    summaries = scored.groupby(pd.cut(scored.burden, [0, .2, .5, .8, 1.000001]), observed=False).agg(
        n_events=("patient", "size"), n_patients=("patient", "nunique"),
        density_median=("observed_density", "median"),
        z_median=("surrogate_z", "median"),
        z_defined=("surrogate_z", "count"),
        target_duration_median_sec=("target_duration_sec", "median"),
    ).reset_index(names="burden_stratum")
    summary = pd.DataFrame(metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "zenodo_conditional_surrogate_prediction_v2.csv", index=False)
    summaries.to_csv(OUT / "zenodo_conditional_surrogate_strata_v2.csv", index=False)
    null_summary.to_csv(OUT / "zenodo_conditional_surrogate_null_summary_v2.csv", index=False)
    influence_specs = {
        "history_plus_density": base + ["observed_density"],
        "history_plus_surrogate_z": base + ["surrogate_z"],
        "flexible_burden_history": base + ["burden_sq", "burden_cube"],
        "flexible_burden_plus_density_interaction": base + ["burden_sq", "burden_cube", "observed_density", "density_x_burden"],
        "flexible_burden_plus_surrogate_interaction": base + ["burden_sq", "burden_cube", "surrogate_z", "surrogate_z_x_burden"],
    }
    influence_rows = []
    for omitted in sorted(scored.patient.unique()):
        reduced = scored[scored.patient != omitted]
        reference = cv_patient_errors(reduced.dropna(subset=base + ["log_target_duration"]), base)
        flexible_reference = cv_patient_errors(
            reduced.dropna(subset=base + ["burden_sq", "burden_cube", "log_target_duration"]),
            base + ["burden_sq", "burden_cube"])
        for name, features in influence_specs.items():
            subset = reduced.dropna(subset=features + ["log_target_duration"])
            errors = cv_patient_errors(subset, features)
            shared = reference.index.intersection(errors.index)
            row = {"omitted_patient": omitted, "model": name,
                   "n_patients": len(shared),
                   "delta_rmse_vs_conventional": float(errors.loc[shared].mean() - reference.loc[shared].mean())}
            if name.startswith("flexible_burden_plus_"):
                shared_flexible = flexible_reference.index.intersection(errors.index)
                row["delta_rmse_vs_flexible_burden"] = float(
                    errors.loc[shared_flexible].mean() - flexible_reference.loc[shared_flexible].mean())
            influence_rows.append(row)
    influence = pd.DataFrame(influence_rows)
    influence_summary = influence.groupby("model").agg(
        n_patients_omitted=("omitted_patient", "nunique"),
        leave_one_out_delta_min=("delta_rmse_vs_conventional", "min"),
        leave_one_out_delta_median=("delta_rmse_vs_conventional", "median"),
        leave_one_out_delta_max=("delta_rmse_vs_conventional", "max"),
    ).reset_index()
    flexible_influence = influence[influence.delta_rmse_vs_flexible_burden.notna()].groupby("model").agg(
        loo_delta_vs_flexible_min=("delta_rmse_vs_flexible_burden", "min"),
        loo_delta_vs_flexible_median=("delta_rmse_vs_flexible_burden", "median"),
        loo_delta_vs_flexible_max=("delta_rmse_vs_flexible_burden", "max"),
    ).reset_index()
    influence_summary = influence_summary.merge(flexible_influence, on="model", how="left")
    influence_summary.to_csv(OUT / "zenodo_conditional_surrogate_influence_v2.csv", index=False)
    print("Eligible events:", len(scored), "patients:", scored.patient.nunique())
    print("Undefined primary surrogate z:", int(scored.surrogate_z.isna().sum()))
    print("Undefined edge-constrained z:", int(scored.edge_surrogate_z.isna().sum()))
    print("Undefined anchored z:", int(scored.anchored_surrogate_z.isna().sum()))
    print("Median feasible edge surrogates:", float(scored.n_edge_surrogates.median()))
    print("Median feasible anchored surrogates:", float(scored.n_anchored_surrogates.median()))
    print(summary.to_string(index=False))
    print(summaries.to_string(index=False))
    print(influence_summary.to_string(index=False))


if __name__ == "__main__":
    main()
