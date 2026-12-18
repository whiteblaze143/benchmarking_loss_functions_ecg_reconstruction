"""Exploratory within-patient recent-density associations with later rhythm outcomes."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
module = importlib.util.spec_from_file_location(
    "multimetric", ROOT / "experiments/af_density_longitudinal_phenotype/03_multimetric_independent_window.py")
metric = importlib.util.module_from_spec(module)
module.loader.exec_module(metric)

HOUR = 3600.0
DAY = 24 * HOUR
BASELINE_END = 2 * DAY
COVERAGE = (("strict", 1.0, None),
            ("cov95_unknown_as_nonAF", .95, "unknown_as_nonAF"),
            ("cov95_unknown_as_AF", .95, "unknown_as_AF"))
BOOTSTRAPS = 2000
SEED = 20261224


def transitions_and_complete_runs(group):
    rows = list(group.itertuples(index=False))
    starts, terminations, complete_runs = [], [], []
    for i in range(1, len(rows)):
        left, right = rows[i - 1], rows[i]
        t = float(right.start_sec)
        if abs(float(left.end_sec) - t) > 1e-6:
            continue
        if left.rhythm == "nonAF" and right.rhythm == "AF":
            starts.append(t)
        if left.rhythm == "AF" and right.rhythm == "nonAF":
            terminations.append(t)

    i = 0
    while i < len(rows):
        if rows[i].rhythm != "AF":
            i += 1
            continue
        j = i + 1
        run_end = float(rows[i].end_sec)
        while (j < len(rows) and rows[j].rhythm == "AF"
               and abs(float(rows[j - 1].end_sec) - float(rows[j].start_sec)) <= 1e-6):
            run_end = float(rows[j].end_sec)
            j += 1
        left_bounded = (i > 0 and rows[i - 1].rhythm == "nonAF"
                        and abs(float(rows[i - 1].end_sec) - float(rows[i].start_sec)) <= 1e-6)
        right_bounded = (j < len(rows) and rows[j].rhythm == "nonAF"
                         and abs(run_end - float(rows[j].start_sec)) <= 1e-6)
        if left_bounded and right_bounded:
            complete_runs.append((float(rows[i].start_sec), run_end))
        i = j
    return starts, terminations, complete_runs


def window_outcomes(group, start, end, fill, coverage_min):
    w = metric.one_window(group, start, end - start, fill)
    if w["coverage"] + 1e-10 < coverage_min:
        return w, {}
    selected = group[(group.start_sec < end) & (group.end_sec > start)]
    spans = [(max(start, float(r.start_sec)), min(end, float(r.end_sec)), r.rhythm)
             for r in selected.itertuples(index=False)]
    af_hours = sum(b - a for a, b, rhythm in spans if rhythm == "AF") / HOUR
    nonaf_hours = sum(b - a for a, b, rhythm in spans if rhythm == "nonAF") / HOUR
    known_hours = af_hours + nonaf_hours
    observed_fraction = af_hours / known_hours if known_hours > 0 else np.nan
    starts, terminations, runs = transitions_and_complete_runs(group)
    init_n = sum(start < t < end for t in starts)
    term_n = sum(start < t < end for t in terminations)
    complete = [(a, b) for a, b in runs if a >= start + 1e-6 and b <= end - 1e-6]
    longest = max((b - a for a, b in complete), default=0.0) / HOUR
    return w, {
        "future_burden": w["metrics"]["af_burden"],
        "future_observed_af_fraction": observed_fraction,
        "future_known_AF_hours": af_hours,
        "future_known_nonAF_hours": nonaf_hours,
        "future_initiation_count": init_n,
        "future_termination_count": term_n,
        "future_initiation_rate_per_nonAF_hour": init_n / nonaf_hours if nonaf_hours > 0 else np.nan,
        "future_termination_rate_per_AF_hour": term_n / af_hours if af_hours > 0 else np.nan,
        "future_longest_complete_AF_run_hours": longest,
        "future_any_complete_AF_run_ge6h": int(longest >= 6.0),
    }


def build_pairs(data):
    rows, flows = [], []
    for patient, group in data.groupby("patient", sort=True):
        group = group.sort_values(["start_sec", "end_sec"]).reset_index(drop=True)
        duration = float(group.end_sec.max())
        for scenario, min_coverage, fill in COVERAGE:
            base = metric.one_window(group, 0.0, BASELINE_END, fill)
            baseline_density = base["metrics"]["charitos_density"]
            base_pass = base["coverage"] + 1e-10 >= min_coverage and np.isfinite(baseline_density)
            base_24 = [metric.one_window(group, j * DAY, DAY, fill) for j in (0, 1)]
            base24 = [w["metrics"]["charitos_density"]
                      if w["coverage"] + 1e-10 >= min_coverage else np.nan for w in base_24]
            disagreement = abs(base24[0] - base24[1]) if np.isfinite(base24).all() else np.nan
            n_candidate = n_predictor_pass = n_outcome_pass = n_density_pair = 0
            if base_pass:
                start = BASELINE_END
                while start + 2 * DAY <= duration + 1e-6:
                    n_candidate += 1
                    recent = metric.one_window(group, start, DAY, fill)
                    recent_density = recent["metrics"]["charitos_density"]
                    recent_pass = (recent["coverage"] + 1e-10 >= min_coverage
                                   and np.isfinite(recent_density))
                    if recent_pass:
                        n_predictor_pass += 1
                        future_start = start + DAY
                        future, outcomes = window_outcomes(
                            group, future_start, future_start + DAY, fill, min_coverage)
                        if future["coverage"] + 1e-10 >= min_coverage:
                            n_outcome_pass += 1
                            if outcomes:
                                n_density_pair += 1
                                rows.append({
                                    "patient": str(patient), "scenario": scenario,
                                    "pair_index": int((start - BASELINE_END) / DAY),
                                    "baseline_density": baseline_density,
                                    "recent_density": recent_density,
                                    "density_deviation": recent_density - baseline_density,
                                    "recent_burden": recent["metrics"]["af_burden"],
                                    "baseline_24h_disagreement": disagreement,
                                    "future_coverage": future["coverage"],
                                    **outcomes,
                                })
                    start += DAY
            flows.append({
                "scenario": scenario, "patient": str(patient),
                "baseline_coverage": base["coverage"],
                "baseline_density_defined": bool(base_pass),
                "baseline_24h_disagreement_defined": bool(np.isfinite(disagreement)),
                "candidate_lagged_pairs": n_candidate,
                "recent_window_pass_and_density_defined": n_predictor_pass,
                "future_window_coverage_pass": n_outcome_pass,
                "eligible_density_outcome_pairs": n_density_pair,
            })
    return pd.DataFrame(rows), pd.DataFrame(flows)


def fit_fixed_effect(frame, outcome, interaction=False, density_col="recent_density"):
    cols = ["patient", density_col, "recent_burden", outcome]
    if interaction:
        cols.append("baseline_24h_disagreement")
    x = frame[cols].dropna().copy()
    counts = x.groupby("patient").size()
    x = x[x.patient.isin(counts[counts >= 2].index)].copy()
    if x.patient.nunique() < 5:
        return None

    patient = x.patient.astype(str).to_numpy()
    _, group, group_n = np.unique(patient, return_inverse=True, return_counts=True)
    n_groups = len(group_n)
    d = x[density_col].to_numpy(float)
    burden = x.recent_burden.to_numpy(float)
    y = x[outcome].to_numpy(float)
    d_within = d - np.bincount(group, weights=d)[group] / group_n[group]
    burden_within = burden - np.bincount(group, weights=burden)[group] / group_n[group]
    if np.ptp(d_within) <= 1e-10 or np.ptp(y) <= 1e-10:
        return None

    predictors = [d_within, burden_within]
    if interaction:
        reliability = x.baseline_24h_disagreement.to_numpy(float)
        rel_mean = np.bincount(group, weights=reliability) / group_n
        rel_sd = float(np.std(rel_mean, ddof=0))
        if not np.isfinite(rel_sd) or rel_sd <= 1e-10:
            return None
        interaction_raw = d_within * ((rel_mean[group] - float(rel_mean.mean())) / rel_sd)
        interaction_within = interaction_raw - (
            np.bincount(group, weights=interaction_raw)[group] / group_n[group])
        predictors.append(interaction_within)

    y_within = y - np.bincount(group, weights=y)[group] / group_n[group]
    design = np.column_stack(predictors)
    weights = 1.0 / group_n[group]
    rootw = np.sqrt(weights)
    coef = np.linalg.lstsq(design * rootw[:, None], y_within * rootw, rcond=None)[0]
    result = {"recent_density_effect_per_0_1": float(coef[0] * .1),
              "n_patients": n_groups, "n_pairs": len(x)}
    if interaction:
        result["recent_density_interaction_per_0_1_per_SD_baseline_disagreement"] = float(coef[2] * .1)
    return result

def bootstrap_fixed_effect(frame, outcome, interaction, seed, density_col="recent_density"):
    if interaction:
        frame = frame.dropna(subset=["baseline_24h_disagreement"])
    eligible_counts = frame.groupby("patient").size()
    frame = frame[frame.patient.isin(eligible_counts[eligible_counts >= 2].index)].copy()
    point = fit_fixed_effect(frame, outcome, interaction, density_col)
    if point is None:
        return None
    patients = frame["patient"].dropna().unique()
    rng = np.random.default_rng(seed)
    main_draws, interaction_draws = [], []
    for rep in range(BOOTSTRAPS):
        selected = rng.choice(patients, size=len(patients), replace=True)
        pieces = []
        for ix, patient in enumerate(selected):
            part = frame[frame.patient == patient].copy()
            part["patient"] = f"boot{ix}"
            pieces.append(part)
        draw = fit_fixed_effect(pd.concat(pieces, ignore_index=True), outcome, interaction,
                                density_col)
        if draw is not None:
            main_draws.append(draw["recent_density_effect_per_0_1"])
            if interaction:
                interaction_draws.append(
                    draw["recent_density_interaction_per_0_1_per_SD_baseline_disagreement"])
    if (len(main_draws) < .8 * BOOTSTRAPS
            or (interaction and len(interaction_draws) < .8 * BOOTSTRAPS)):
        return None
    result = {"recent_density_effect_per_0_1": point["recent_density_effect_per_0_1"],
              "density_ci_low": float(np.quantile(main_draws, .025)),
              "density_ci_high": float(np.quantile(main_draws, .975)),
              "n_patients": point["n_patients"], "n_pairs": point["n_pairs"],
              "valid_bootstraps": len(main_draws)}
    if interaction:
        result.update({
            "recent_density_interaction_per_0_1_per_SD_baseline_disagreement":
                point["recent_density_interaction_per_0_1_per_SD_baseline_disagreement"],
            "interaction_ci_low": float(np.quantile(interaction_draws, .025)),
            "interaction_ci_high": float(np.quantile(interaction_draws, .975)),
            "valid_interaction_bootstraps": len(interaction_draws),
        })
    return result


def run():
    data = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    pairs, flow = build_pairs(data)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(PRIVATE / "patient_density_outcome_pairs_private_v2.parquet", index=False)
    flow.to_csv(PRIVATE / "patient_density_outcome_flow_private_v2.csv", index=False)
    flow_summary = flow.groupby("scenario", sort=True).agg(
        n_records=("patient", "nunique"),
        records_with_defined_baseline=("baseline_density_defined", "sum"),
        records_with_baseline_reliability_proxy=("baseline_24h_disagreement_defined", "sum"),
        candidate_pairs=("candidate_lagged_pairs", "sum"),
        recent_windows_passing=("recent_window_pass_and_density_defined", "sum"),
        future_windows_passing=("future_window_coverage_pass", "sum"),
        eligible_density_outcome_pairs=("eligible_density_outcome_pairs", "sum"),
    ).reset_index()
    flow_summary.to_csv(OUT / "zenodo_patient_density_outcome_flow_v2.csv", index=False)
    support = pairs.groupby("scenario", sort=True).agg(
        n_records=("patient", "nunique"), n_pairs=("patient", "size"),
        median_known_AF_hours=("future_known_AF_hours", "median"),
        q25_known_AF_hours=("future_known_AF_hours", lambda x: float(x.quantile(.25))),
        q75_known_AF_hours=("future_known_AF_hours", lambda x: float(x.quantile(.75))),
        median_known_nonAF_hours=("future_known_nonAF_hours", "median"),
        q25_known_nonAF_hours=("future_known_nonAF_hours", lambda x: float(x.quantile(.25))),
        q75_known_nonAF_hours=("future_known_nonAF_hours", lambda x: float(x.quantile(.75))),
        observed_AF_initiation_count=("future_initiation_count", "sum"),
        observed_AF_termination_count=("future_termination_count", "sum"),
        windows_with_complete_AF_episode=("future_longest_complete_AF_run_hours",
                                          lambda x: int((x > 0).sum())),
        windows_with_complete_AF_episode_ge6h=("future_any_complete_AF_run_ge6h", "sum"),
    ).reset_index()
    positive_6h = pairs[pairs.future_any_complete_AF_run_ge6h == 1]
    support["patients_with_complete_AF_episode_ge6h"] = (
        support.scenario.map(positive_6h.groupby("scenario").patient.nunique()).fillna(0).astype(int))
    support.to_csv(OUT / "zenodo_patient_density_outcome_support_v2.csv", index=False)

    outcomes = ["future_burden", "future_observed_af_fraction",
                "future_initiation_rate_per_nonAF_hour",
                "future_termination_rate_per_AF_hour",
                "future_longest_complete_AF_run_hours"]
    results = []
    equivalence = []
    for scenario in [x[0] for x in COVERAGE]:
        scenario_data = pairs[pairs.scenario == scenario]
        for outcome_ix, outcome in enumerate(outcomes):
            eligible = scenario_data.dropna(subset=["recent_density", "density_deviation",
                                                     "recent_burden", outcome])
            for interaction in (False, True):
                interaction_data = (eligible.dropna(subset=["baseline_24h_disagreement"])
                                    if interaction else eligible)
                recent_point = fit_fixed_effect(interaction_data, outcome, interaction,
                                                density_col="recent_density")
                baseline_deviation_point = fit_fixed_effect(
                    interaction_data, outcome, interaction, density_col="density_deviation")
                equivalence.append({
                    "scenario": scenario, "outcome": outcome,
                    "interaction": interaction,
                    "status": "verified" if recent_point and baseline_deviation_point else "not_estimable",
                    "n_patients": recent_point["n_patients"] if recent_point else 0,
                    "n_pairs": recent_point["n_pairs"] if recent_point else 0,
                    "recent_density_effect_per_0_1": (
                        recent_point["recent_density_effect_per_0_1"] if recent_point else np.nan),
                    "baseline_deviation_effect_per_0_1": (
                        baseline_deviation_point["recent_density_effect_per_0_1"]
                        if baseline_deviation_point else np.nan),
                    "absolute_coefficient_difference": (
                        abs(recent_point["recent_density_effect_per_0_1"]
                            - baseline_deviation_point["recent_density_effect_per_0_1"])
                        if recent_point and baseline_deviation_point else np.nan),
                })
                estimate = bootstrap_fixed_effect(
                    interaction_data, outcome, interaction,
                    SEED + outcome_ix * 100 + int(interaction) * 10 + len(scenario))
                terms = (["recent_density_x_baseline_disagreement"]
                         if interaction else ["within_patient_recent_density"])
                if estimate is None:
                    used = interaction_data
                    patient_counts = used.groupby("patient").size()
                    n_used = int((patient_counts >= 2).sum())
                    n_pairs_used = int(patient_counts[patient_counts >= 2].sum())
                    for term in terms:
                        results.append({"scenario": scenario, "outcome": outcome,
                                        "term": term, "status": "not_estimable",
                                        "n_patients": n_used, "n_pairs": n_pairs_used})
                    continue
                if not interaction:
                    results.append({"scenario": scenario, "outcome": outcome,
                                    "term": "within_patient_recent_density", "status": "estimated",
                                    **{k: v for k, v in estimate.items()
                                       if not k.startswith("recent_density_interaction_")}})
                if interaction:
                    results.append({"scenario": scenario, "outcome": outcome,
                                    "term": "recent_density_x_baseline_disagreement",
                                    "status": "estimated",
                                    "effect_per_0_1_per_SD": estimate[
                                        "recent_density_interaction_per_0_1_per_SD_baseline_disagreement"],
                                    "ci_low": estimate["interaction_ci_low"],
                                    "ci_high": estimate["interaction_ci_high"],
                                    "n_patients": estimate["n_patients"], "n_pairs": estimate["n_pairs"],
                                    "valid_bootstraps": estimate["valid_interaction_bootstraps"]})
    result = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "zenodo_patient_density_outcome_associations_v2.csv", index=False)
    pd.DataFrame(equivalence).to_csv(
        OUT / "zenodo_patient_density_parameterization_equivalence_v2.csv", index=False)
    print("Lagged window flow by scenario:")
    print(flow_summary.to_string(index=False))
    print("Observed transition and exposure support:")
    print(support.to_string(index=False))
    print("Association estimates:")
    print(result.to_string(index=False))


if __name__ == "__main__":
    run()
