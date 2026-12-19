"""Exploratory multimetric reliability on non-overlapping Zenodo windows.

Uses the already mapped 39-record interval timeline. Unknown time is retained
as unknown in the strict analysis; relaxed coverage rows are explicit AF and
non-AF point-imputation sensitivities. Participant-level rows remain outside Git.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/viability_audit_local/rhythm_intervals_gap10s.parquet")
PRIVATE = Path("/data/mithunmanivannan/datasets/zenodo_23921320/longitudinal_phenotype_local")
OUT = ROOT / "experiments/af_density_longitudinal_phenotype/results"
sys.path.insert(0, str(ROOT / "experiments/af_density_termination"))
sys.path.insert(0, str(ROOT / "experiments/af_density"))
from density_fast import exact_density
from metrics import discrete_pattern_from_runs

HORIZONS = (6, 12, 24, 48, 72)
COVERAGE = (1.0, 0.99, 0.9722, 0.95)
GAP_CAPS = (None, 10.0, 3.0, 2.0)
BOOTSTRAPS = 1000
SEED = 20261218
TOL = 1e-5
METRICS = ("charitos_density", "af_burden", "butkuviene_density",
           "butkuviene_aggregation", "episode_count", "longest_episode_share")


def merge_spans(spans):
    spans = sorted((float(a), float(b)) for a, b in spans if b > a + 1e-9)
    out = []
    for a, b in spans:
        if out and a <= out[-1][1] + 1e-7:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def one_window(g, start, duration, fill):
    end = start + duration
    af_spans, unknown_spans = [], []
    beat_states = []
    for row in g.itertuples(index=False):
        a = max(start, float(row.start_sec))
        b = min(end, float(row.end_sec))
        if b > a:
            span = (a - start, b - start)
            if row.rhythm == "AF":
                af_spans.append(span)
            elif row.rhythm == "unknown":
                unknown_spans.append(span)
        # The existing map assigns each label to [QRS_i, QRS_{i+1}); row start
        # is therefore used as that beat's time coordinate for beat metrics.
        if start <= float(row.start_sec) < end:
            beat_states.append(row.rhythm)

    unknown_s = sum(b - a for a, b in unknown_spans)
    coverage = max(0.0, min(1.0, 1.0 - unknown_s / duration))
    unknown_spans = merge_spans(unknown_spans)
    max_unknown_gap = max((b - a for a, b in unknown_spans), default=0.0)
    raw_beat_unknown_fraction = (sum(s == "unknown" for s in beat_states) / len(beat_states)
                                 if beat_states else np.nan)
    if fill == "unknown_as_AF":
        selected = merge_spans(af_spans + unknown_spans)
        beat_states = ["AF" if s == "unknown" else s for s in beat_states]
    elif fill == "unknown_as_nonAF":
        selected = merge_spans(af_spans)
        beat_states = ["nonAF" if s == "unknown" else s for s in beat_states]
    else:
        selected = merge_spans(af_spans)
        if unknown_s > TOL:
            return {"coverage": coverage, "max_unknown_gap_sec": max_unknown_gap,
                    "state": "insufficient_coverage", "metrics": {m: np.nan for m in METRICS},
                    "n_beats": len(beat_states), "beat_unknown_fraction": raw_beat_unknown_fraction}

    af_s = sum(b - a for a, b in selected)
    burden = af_s / duration
    if burden <= 1e-10:
        state = "no_AF"
    elif burden >= 1 - 1e-10:
        state = "continuous_AF"
    else:
        state = "mixed_AF"

    density = float(exact_density(selected, duration)) if 0 < burden < 1 else np.nan
    lengths = [b - a for a, b in selected]
    longest_share = max(lengths) / af_s if af_s > 0 else np.nan
    episode_count = len(selected)

    unknown_fraction = raw_beat_unknown_fraction
    labels = [1 if s == "AF" else 0 for s in beat_states]
    n_beats = len(labels)
    beat_runs = []
    i = 0
    while i < n_beats:
        if labels[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < n_beats and labels[j] == 1:
            j += 1
        beat_runs.append((i, j))
        i = j
    btk = discrete_pattern_from_runs(beat_runs, n_beats) if n_beats else {"density": None, "aggregation": None}
    values = {
        "charitos_density": density,
        "af_burden": burden,
        "butkuviene_density": btk["density"],
        "butkuviene_aggregation": btk["aggregation"],
        "episode_count": float(episode_count),
        "longest_episode_share": longest_share,
    }
    return {"coverage": coverage, "max_unknown_gap_sec": max_unknown_gap,
            "state": state, "metrics": values, "n_beats": n_beats,
            "beat_unknown_fraction": unknown_fraction}


def unbalanced_icc(groups):
    """One-way random-effects single-measure ICC(1,1), unbalanced groups."""
    clean = [np.asarray(g, float) for g in groups if len(g) >= 1]
    m = len(clean)
    sizes = np.array([len(g) for g in clean], float)
    n = int(sizes.sum())
    if m < 3 or n <= m:
        return None
    grand = sum(g.sum() for g in clean) / n
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in clean) / (m - 1)
    msw = sum(np.square(g - g.mean()).sum() for g in clean) / (n - m)
    k0 = (n - np.square(sizes).sum() / n) / (m - 1)
    if k0 <= 0 or msb + (k0 - 1) * msw <= 0:
        return None
    var_between = (msb - msw) / k0
    denom = var_between + msw
    return {"icc1_1": var_between / denom if denom > 0 else np.nan,
            "between_variance": var_between, "within_variance": msw,
            "within_sd": np.sqrt(max(msw, 0.0)), "n_patients": m, "n_windows": n}


def paired_stats(pairs):
    x = np.asarray(pairs, float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 3:
        return None
    n = len(x)
    msb = 2 * np.square(x.mean(axis=1) - x.mean()) .sum() / (n - 1)
    msw = np.square(x - x.mean(axis=1)[:, None]).sum() / n
    denom = msb + msw
    icc = (msb - msw) / denom if denom > 0 else np.nan
    diff = x[:, 1] - x[:, 0]
    sd = np.std(diff, ddof=1)
    rho = float(spearmanr(x[:, 0], x[:, 1]).statistic) if np.ptp(x[:, 0]) and np.ptp(x[:, 1]) else np.nan
    return {"icc1_1": float(icc), "spearman": rho,
            "mean_difference": float(diff.mean()),
            "loa_low": float(diff.mean() - 1.96 * sd),
            "loa_high": float(diff.mean() + 1.96 * sd),
            "within_pair_sd": float(np.sqrt(msw))}


def patient_boot(groups, stat_fn, rng, draws=BOOTSTRAPS):
    if len(groups) < 3:
        return {}
    keys = list(groups)
    vals = {k: [] for k in stat_fn(list(groups.values())).keys()}
    for _ in range(draws):
        chosen = rng.integers(0, len(keys), len(keys))
        sample = [groups[keys[i]] for i in chosen]
        est = stat_fn(sample)
        if est:
            for key, value in est.items():
                if np.isfinite(value):
                    vals[key].append(value)
    return {f"{key}_ci_low": float(np.quantile(v, .025)) if v else np.nan
            for key, v in vals.items()} | {
            f"{key}_ci_high": float(np.quantile(v, .975)) if v else np.nan
            for key, v in vals.items()}


def build_windows():
    df = pd.read_parquet(SOURCE).sort_values(["patient", "start_sec", "end_sec"])
    out = []
    for patient, g in df.groupby("patient", sort=True):
        g = g.reset_index(drop=True)
        end = float(g.end_sec.iloc[-1])
        for h in HORIZONS:
            duration = h * 3600.0
            n_blocks = int(np.floor((end + TOL) / duration))
            for j in range(n_blocks):
                start = j * duration
                raw = one_window(g, start, duration, None)
                for regime, threshold, fill, cap, win in [("strict", 1.0, None, None, raw)]:
                    passes = raw["coverage"] >= threshold - 1e-10
                    if cap is not None:
                        passes = passes and raw["max_unknown_gap_sec"] <= cap + 1e-8
                    state = win["state"] if passes else "insufficient_coverage"
                    metrics = win["metrics"] if passes else {m: np.nan for m in METRICS}
                    out.append({"patient": patient, "horizon_h": h, "block": j,
                                "start_h": start / 3600, "regime": regime,
                                "coverage_threshold": threshold, "unknown_fill": "none",
                                "max_unknown_gap_cap_sec": cap,
                                "coverage": raw["coverage"],
                                "max_unknown_gap_sec": raw["max_unknown_gap_sec"],
                                "state": state, "beat_count": raw["n_beats"],
                                "beat_unknown_fraction": raw["beat_unknown_fraction"], **metrics})
                for threshold in COVERAGE[1:]:
                    for fill in ("unknown_as_nonAF", "unknown_as_AF"):
                        win = one_window(g, start, duration, fill)
                        for cap in GAP_CAPS:
                            regime = f"cov{int(round(threshold*10000)):04d}_{fill}_{'nogap' if cap is None else f'gap{int(cap)}s'}"
                            passes = raw["coverage"] >= threshold - 1e-10
                            if cap is not None:
                                passes = passes and raw["max_unknown_gap_sec"] <= cap + 1e-8
                            state = win["state"] if passes else "insufficient_coverage"
                            metrics = win["metrics"] if passes else {m: np.nan for m in METRICS}
                            out.append({"patient": patient, "horizon_h": h, "block": j,
                                        "start_h": start / 3600, "regime": regime,
                                        "coverage_threshold": threshold, "unknown_fill": fill,
                                        "max_unknown_gap_cap_sec": cap,
                                        "coverage": raw["coverage"],
                                        "max_unknown_gap_sec": raw["max_unknown_gap_sec"],
                                        "state": state, "beat_count": win["n_beats"],
                                        "beat_unknown_fraction": raw["beat_unknown_fraction"], **metrics})
    windows = pd.DataFrame(out)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(PRIVATE / "multimetric_reliability_windows_private.parquet", index=False)
    return windows


def summarize(windows):
    rng = np.random.default_rng(SEED)
    summary, flow = [], []
    for (h, regime), x in windows.groupby(["horizon_h", "regime"], sort=True):
        eligible = x[x.state != "insufficient_coverage"]
        flow.append({"horizon_h": h, "regime": regime,
                     "candidate_windows": len(x),
                     "coverage_pass_windows": len(eligible),
                     "n_patients_coverage_pass": eligible.patient.nunique(),
                     "n_zero_af": int((eligible.state == "no_AF").sum()),
                     "n_continuous_af": int((eligible.state == "continuous_AF").sum()),
                     "n_mixed_af": int((eligible.state == "mixed_AF").sum()),
                     "n_undefined_charitos": int(eligible.charitos_density.isna().sum()),
                     "n_undefined_butkuviene": int(eligible.butkuviene_density.isna().sum()),
                     "n_ceiling_charitos": int((eligible.charitos_density >= 1 - 1e-8).sum()),
                     "n_ceiling_butkuviene": int((eligible.butkuviene_density >= 1 - 1e-8).sum())})
        for metric in METRICS:
            y = eligible[np.isfinite(eligible[metric])]
            groups = {p: g[metric].to_numpy(float) for p, g in y.groupby("patient") if len(g) >= 2}
            point = unbalanced_icc(list(groups.values())) if len(groups) >= 3 else None
            row = {"horizon_h": h, "regime": regime, "metric": metric,
                   "n_patients_with_2plus_windows": len(groups),
                   "n_defined_windows_in_repeated_patients": int(sum(len(v) for v in groups.values())),
                   "status": "estimable" if point else "not_estimable"}
            if point:
                row.update(point)
                row.update(patient_boot(groups, unbalanced_icc, rng))
                patient_sds = [float(np.std(v, ddof=1)) for v in groups.values()]
                row["mean_patient_within_sd"] = float(np.mean(patient_sds))
                row["median_patient_within_sd"] = float(np.median(patient_sds))
            summary.append(row)

            # One earliest adjacent defined pair per patient for test-retest
            # rank agreement and Bland-Altman. All blocks still feed ICC above.
            pair_rows = []
            for patient, g in eligible.sort_values("block").groupby("patient"):
                g = g[g[metric].notna()].sort_values("block")
                blocks = g.block.to_numpy(int)
                for a in range(len(g) - 1):
                    if blocks[a + 1] == blocks[a] + 1:
                        pair_rows.append((patient, float(g.iloc[a][metric]),
                                          float(g.iloc[a + 1][metric]),
                                          float(g.iloc[a].af_burden), float(g.iloc[a + 1].af_burden)))
                        break
            pair_df = pd.DataFrame(pair_rows, columns=["patient", "first", "second", "burden1", "burden2"])
            stats = paired_stats(np.array([[r.first, r.second] for r in pair_df.itertuples(index=False)])) if len(pair_df) >= 3 else None
            if stats:
                prow = {"horizon_h": h, "regime": regime, "metric": metric,
                        "n_patients": len(pair_df), **stats}
                # Paired bootstrap with one paired measurement per patient.
                pairs_arr = pair_df[["first", "second"]].to_numpy(float)
                boot_stats = {k: [] for k in stats}
                for _ in range(BOOTSTRAPS):
                    sample = pairs_arr[rng.integers(0, len(pairs_arr), len(pairs_arr))]
                    est = paired_stats(sample)
                    if est:
                        for k in boot_stats:
                            if np.isfinite(est[k]):
                                boot_stats[k].append(est[k])
                for k, values in boot_stats.items():
                    prow[f"{k}_ci_low"] = float(np.quantile(values, .025)) if values else np.nan
                    prow[f"{k}_ci_high"] = float(np.quantile(values, .975)) if values else np.nan
                summary[-1].update({f"paired_{k}": v for k, v in prow.items() if k not in ("horizon_h", "regime", "metric")})
    return pd.DataFrame(summary), pd.DataFrame(flow)


def summarize_defined_states(windows):
    rng = np.random.default_rng(SEED + 29)
    rows = []
    for (h, regime), x in windows.groupby(["horizon_h", "regime"], sort=True):
        patient_metrics = {"all_state": {}, "defined": {}, "three_state": {}}
        pair_counts = {"all_state": 0, "defined": 0, "three_state": 0}
        for patient, g in x.sort_values("block").groupby("patient"):
            states = g.state.to_list()
            all_agree, defined_agree, three_agree = [], [], []
            for a, b in zip(states, states[1:]):
                all_agree.append(float(a == b))
                if a != "insufficient_coverage" and b != "insufficient_coverage":
                    defined_agree.append(float((a == "mixed_AF") == (b == "mixed_AF")))
                    three_agree.append(float(a == b))
            for name, values in (("all_state", all_agree), ("defined", defined_agree), ("three_state", three_agree)):
                if values:
                    patient_metrics[name][patient] = float(np.mean(values))
                    pair_counts[name] += len(values)
        for name, metrics in patient_metrics.items():
            vals = list(metrics.values())
            row = {"horizon_h": h, "regime": regime,
                   "agreement_type": name, "adjacent_pairs": pair_counts[name],
                   "n_patients": len(vals),
                   "mean_patient_agreement": float(np.mean(vals)) if vals else np.nan,
                   "status": "estimable" if len(vals) >= 3 else "not_estimable"}
            if len(vals) >= 3:
                samples = rng.integers(0, len(vals), (BOOTSTRAPS, len(vals)))
                boot = np.asarray(vals)[samples].mean(axis=1)
                row["ci_low"] = float(np.quantile(boot, .025))
                row["ci_high"] = float(np.quantile(boot, .975))
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_conditional_burden(windows):
    """Earliest adjacent Charitos-density pair per patient, stratified by burden."""
    rng = np.random.default_rng(SEED + 17)
    rows = []
    for (h, regime), x in windows.groupby(["horizon_h", "regime"], sort=True):
        x = x[x.state != "insufficient_coverage"]
        pairs = []
        for patient, g in x.sort_values("block").groupby("patient"):
            g = g[g.charitos_density.notna()].sort_values("block")
            for j in range(len(g) - 1):
                a, b = g.iloc[j], g.iloc[j + 1]
                if int(b.block) == int(a.block) + 1:
                    pairs.append({"patient": patient, "first": float(a.charitos_density),
                                  "second": float(b.charitos_density),
                                  "mean_burden": float((a.af_burden + b.af_burden) / 2)})
                    break
        pair_df = pd.DataFrame(pairs)
        if pair_df.empty:
            continue
        pair_df["burden_stratum"] = np.select(
            [pair_df.mean_burden < .2, pair_df.mean_burden <= .8],
            ["<0.20", "0.20-0.80"], default=">0.80")
        for stratum, sg in pair_df.groupby("burden_stratum"):
            est = paired_stats(sg[["first", "second"]].to_numpy(float)) if len(sg) >= 3 else None
            row = {"horizon_h": h, "regime": regime, "metric": "charitos_density",
                   "mean_pair_burden_stratum": stratum, "n_patients": len(sg),
                   "status": "estimable" if est else "not_estimable", **(est or {})}
            if est:
                vals = {k: [] for k in est}
                arr = sg[["first", "second"]].to_numpy(float)
                for _ in range(BOOTSTRAPS):
                    sample = arr[rng.integers(0, len(arr), len(arr))]
                    boot = paired_stats(sample)
                    if boot:
                        for k in vals:
                            if np.isfinite(boot[k]):
                                vals[k].append(boot[k])
                for k, v in vals.items():
                    row[f"{k}_ci_low"] = float(np.quantile(v, .025)) if v else np.nan
                    row[f"{k}_ci_high"] = float(np.quantile(v, .975)) if v else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--conditional-only", action="store_true")
    parser.add_argument("--state-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only or args.conditional_only or args.state_only:
        windows = pd.read_parquet(PRIVATE / "multimetric_reliability_windows_private.parquet")
    else:
        windows = build_windows()
    if args.conditional_only:
        conditional = summarize_conditional_burden(windows)
        OUT.mkdir(parents=True, exist_ok=True)
        conditional.to_csv(OUT / "zenodo_reliability_conditional_burden.csv", index=False)
        print("Conditional burden-stratified Charitos reliability rows:", len(conditional))
        return
    if args.state_only:
        states = summarize_defined_states(windows)
        OUT.mkdir(parents=True, exist_ok=True)
        states.to_csv(OUT / "zenodo_defined_state_agreement.csv", index=False)
        print("Defined-state agreement rows:", len(states))
        return
    estimates, flows = summarize(windows)
    states = summarize_defined_states(windows)
    conditional = summarize_conditional_burden(windows)
    OUT.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(OUT / "zenodo_reliability_multimetric_summary.csv", index=False)
    flows.to_csv(OUT / "zenodo_reliability_multimetric_flow.csv", index=False)
    states.to_csv(OUT / "zenodo_defined_state_agreement.csv", index=False)
    conditional.to_csv(OUT / "zenodo_reliability_conditional_burden.csv", index=False)
    print("Aggregate flow:")
    print(flows.to_string(index=False))
    print("Aggregate reliability summary rows:", len(estimates))


if __name__ == "__main__":
    main()
