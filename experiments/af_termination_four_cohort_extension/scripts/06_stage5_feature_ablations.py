#!/home/mithunmanivannan/.venv/bin/python3
"""
Four-Cohort Extension — Step 6 (Stage V):
- Exhaustive 2^7 = 128 feature-family subset ablations across {B, C, R, D, L, T, F}
  and all 14 training subsets (1,792 cached fits per model) for M03_RegDiscreteLogit & M17_LogisticHazard
- 19 targeted ablations + permutation importance (M03, M14, M17)
- Termination-history (T) component decomposition (counts, raw rate, EB rate, log1p)
- Density-availability & missingness ablation (defined-density vs zero-burden vs full cohort)
Outputs:
  - feature_subset_ablation_results.csv
  - targeted_feature_ablations.csv
  - termination_history_decomposition.csv
  - density_availability_ablation.csv
"""
import itertools
import multiprocessing as mp
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "experiments/af_termination_four_cohort_extension"
RES = EXT / "results"
RES_ABL = RES / "feature_ablations"
RES_ABL.mkdir(parents=True, exist_ok=True)
ZDIR = Path(os.environ.get("ZENODO_V6_DIR", "/data/mithunmanivannan/datasets/zenodo_23921320"))
LOCAL_OUT = ZDIR / "four_cohort_extension_local"

sys.path.insert(0, str(EXT / "scripts"))
from common_survival import (
    FEATURE_FAMILIES,
    FAMILY_ORDER,
    LOCKED_ARMS,
    HORIZON,
    compute_ipcw_weights,
    fast_weighted_auroc_brier,
    fit_model_state,
    predict_model_state,
)

COHORTS = ["IRIDIA", "LTAFDB", "SHDB", "ZENODO"]


def all_128_family_subsets():
    out = [()]
    for k in range(1, len(FAMILY_ORDER) + 1):
        out.extend(itertools.combinations(FAMILY_ORDER, k))
    assert len(out) == 128
    return out


def gen_train_and_partitions():
    train_subs = []
    for k in range(1, 4):
        train_subs.extend(itertools.combinations(COHORTS, k))
    parts = []
    for tr in train_subs:
        rem = [c for c in COHORTS if c not in tr]
        for k in range(1, len(rem) + 1):
            for te in itertools.combinations(rem, k):
                parts.append((tr, te))
    return train_subs, parts


def run_one_subset_m03(args):
    fams, df_strict, train_subs, partitions, te_ipcw = args
    fam_lbl = "+".join(fams) if fams else "EMPTY_NULL"
    cols = [c for f in fams for c in FEATURE_FAMILIES[f]]
    mname = "M00_KaplanMeier" if not cols else "M03_RegDiscreteLogit"

    cache = {}
    for tr in train_subs:
        df_tr = df_strict[df_strict["cohort"].isin(tr)].reset_index(drop=True)
        cache[tr] = fit_model_state(mname, df_tr, cols, seed=2026, device="cpu", horizon=HORIZON)

    all_aucs, all_bris = [], []
    loco_aucs, loco_bris = {}, {}
    p11_aucs = []
    for tr, te in partitions:
        st = cache[tr]
        df_te = df_strict[df_strict["cohort"].isin(te)].reset_index(drop=True)
        p_te, _ = predict_model_state(st, df_te)
        yh, wip = te_ipcw[te]
        m = wip > 0
        a, b = fast_weighted_auroc_brier(yh[m], wip[m], np.clip(p_te[m], 1e-4, 1.0 - 1e-4))
        all_aucs.append(a); all_bris.append(b)
        if len(tr) == 3 and len(te) == 1:
            loco_aucs[te[0]] = a; loco_bris[te[0]] = b
        if len(tr) == 1 and len(te) == 1:
            p11_aucs.append(a)

    return {
        "model": "M03_RegDiscreteLogit",
        "family_subset": fam_lbl,
        "n_families": len(fams),
        "n_features": len(cols),
        "has_B": "B" in fams, "has_C": "C" in fams, "has_R": "R" in fams, "has_D": "D" in fams,
        "has_L": "L" in fams, "has_T": "T" in fams, "has_F": "F" in fams,
        "loco_macro_auroc": float(np.mean(list(loco_aucs.values()))),
        "loco_macro_brier": float(np.mean(list(loco_bris.values()))),
        "loco_auroc_IRIDIA": loco_aucs["IRIDIA"],
        "loco_auroc_LTAFDB": loco_aucs["LTAFDB"],
        "loco_auroc_SHDB": loco_aucs["SHDB"],
        "loco_auroc_ZENODO": loco_aucs["ZENODO"],
        "mean_50part_auroc": float(np.mean(all_aucs)),
        "mean_50part_brier": float(np.mean(all_bris)),
        "mean_12single_to_single_auroc": float(np.mean(p11_aucs)),
    }


def _run_one_subset_m17_cpu(args):
    import torch
    torch.set_num_threads(1)
    fams, df_strict, train_subs, partitions, te_ipcw = args
    fam_lbl = "+".join(fams) if fams else "EMPTY_NULL"
    cols = [c for f in fams for c in FEATURE_FAMILIES[f]]
    mname = "M00_KaplanMeier" if not cols else "M17_LogisticHazard"
    cache = {}
    for tr in train_subs:
        df_tr = df_strict[df_strict["cohort"].isin(tr)].reset_index(drop=True)
        cache[tr] = fit_model_state(mname, df_tr, cols, seed=2026, device="cpu", horizon=HORIZON)
    all_aucs, all_bris, p11_aucs = [], [], []
    loco_aucs, loco_bris = {}, {}
    for tr, te in partitions:
        df_te = df_strict[df_strict["cohort"].isin(te)].reset_index(drop=True)
        p_te, _ = predict_model_state(cache[tr], df_te)
        yh, wip = te_ipcw[te]
        m = wip > 0
        a, b = fast_weighted_auroc_brier(yh[m], wip[m], np.clip(p_te[m], 1e-4, 1.0 - 1e-4))
        all_aucs.append(a); all_bris.append(b)
        if len(tr) == 3 and len(te) == 1:
            loco_aucs[te[0]] = a; loco_bris[te[0]] = b
        if len(tr) == 1 and len(te) == 1:
            p11_aucs.append(a)
    return {
        "model": "M17_LogisticHazard",
        "family_subset": fam_lbl,
        "n_families": len(fams),
        "n_features": len(cols),
        "has_B": "B" in fams, "has_C": "C" in fams, "has_R": "R" in fams, "has_D": "D" in fams,
        "has_L": "L" in fams, "has_T": "T" in fams, "has_F": "F" in fams,
        "loco_macro_auroc": float(np.mean(list(loco_aucs.values()))),
        "loco_macro_brier": float(np.mean(list(loco_bris.values()))),
        "loco_auroc_IRIDIA": loco_aucs["IRIDIA"],
        "loco_auroc_LTAFDB": loco_aucs["LTAFDB"],
        "loco_auroc_SHDB": loco_aucs["SHDB"],
        "loco_auroc_ZENODO": loco_aucs["ZENODO"],
        "mean_50part_auroc": float(np.mean(all_aucs)),
        "mean_50part_brier": float(np.mean(all_bris)),
        "mean_12single_to_single_auroc": float(np.mean(p11_aucs)),
    }


def run_all_128_m17(df_strict, fam_subsets, train_subs, partitions, te_ipcw):
    rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_run_one_subset_m17_cpu, [(f, df_strict, train_subs, partitions, te_ipcw) for f in fam_subsets]):
            rows.append(res)
            if len(rows) % 32 == 0:
                print(f"  M17 exhaustive ablation progress: {len(rows)}/128", flush=True)
    return rows


def eval_loco_and_zen(df_strict: pd.DataFrame, mname: str, cols: list[str]):
    aucs, bris = {}, {}
    for c_te in COHORTS:
        tr = df_strict[df_strict["cohort"] != c_te].reset_index(drop=True)
        te = df_strict[df_strict["cohort"] == c_te].reset_index(drop=True)
        st = fit_model_state(mname, tr, cols, seed=2026, device="cuda", horizon=HORIZON)
        p_te, _ = predict_model_state(st, te)
        _, yh, wip = compute_ipcw_weights(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
        m = wip > 0
        a, b = fast_weighted_auroc_brier(yh[m], wip[m], np.clip(p_te[m], 1e-4, 1.0 - 1e-4))
        aucs[c_te] = a; bris[c_te] = b
    return float(np.mean(list(aucs.values()))), float(np.mean(list(bris.values()))), aucs, bris


def main():
    df_strict = pd.read_parquet(LOCAL_OUT / "manifest_four_cohort_strict_gap10s.parquet").reset_index(drop=True)
    # Add derived T-decomposition columns cleanly
    df_strict["f4_raw_rate_fill"] = np.where(
        df_strict["f4_n_prior_resolved_60m"] > 0,
        df_strict["f4_n_prior_term_60m"] / df_strict["f4_n_prior_resolved_60m"],
        0.5,
    )
    df_strict["f4_log1p_term"] = np.log1p(df_strict["f4_n_prior_term_60m"])
    df_strict["f4_log1p_nonterm"] = np.log1p(df_strict["f4_n_prior_nonterm_60m"])
    df_strict["f4_log1p_resolved"] = np.log1p(df_strict["f4_n_prior_resolved_60m"])
    df_strict["has_defined_density"] = df_strict["w6h_density"].notna().astype(float)

    fam_subsets = all_128_family_subsets()
    train_subs, partitions = gen_train_and_partitions()

    te_ipcw = {}
    for _, te in partitions:
        if te not in te_ipcw:
            df_te = df_strict[df_strict["cohort"].isin(te)]
            _, yh, wip = compute_ipcw_weights(np.maximum(df_te["remaining_sec"].to_numpy(float), 1e-3), df_te["terminated"].to_numpy(int), HORIZON)
            te_ipcw[te] = (yh, wip)

    # 1. Exhaustive 128 subsets for M03_RegDiscreteLogit (8 CPU workers) & M17_LogisticHazard (A100 GPU)
    print("Stage V.1: Running 128 x 14 = 1,792 cached fits for M03_RegDiscreteLogit...", flush=True)
    m03_rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(run_one_subset_m03, (f, df_strict, train_subs, partitions, te_ipcw)) for f in fam_subsets]
        for fut in as_completed(futs):
            m03_rows.append(fut.result())

    print("Stage V.1: Running 128 x 14 = 1,792 cached fits for M17_LogisticHazard on A100 GPU...", flush=True)
    m17_rows = run_all_128_m17(df_strict, fam_subsets, train_subs, partitions, te_ipcw)

    sub_df = pd.DataFrame(m03_rows + m17_rows).sort_values(["model", "n_families", "loco_macro_auroc"], ascending=[True, True, False])
    sub_df.to_csv(RES / "feature_subset_ablation_results.csv", index=False)
    sub_df.to_csv(RES_ABL / "feature_subset_ablation_results.csv", index=False)

    # 2. 19 Targeted Feature Ablations + Permutation Importance (M03, M14, M17)
    print("Stage V.2: Running 19 targeted ablations & permutation importance...", flush=True)
    targeted_specs = [
        ("T01_A1_Burden", LOCKED_ARMS["A1_Burden"]),
        ("T02_A2_Burden_Density", LOCKED_ARMS["A2_Burden_Density"]),
        ("T03_Density_Only", ["w6h_density_fill", "w6h_zero"]),
        ("T04_T_PriorOnly", FEATURE_FAMILIES["T"]),
        ("T05_T_plus_Density", FEATURE_FAMILIES["T"] + FEATURE_FAMILIES["F"]),
        ("T06_A3_ConvHistory", LOCKED_ARMS["A3_ConvHistory"]),
        ("T07_A4_Conv_Density", LOCKED_ARMS["A4_ConvHistory_Density"]),
        ("T08_A5_Conv_Pers", LOCKED_ARMS["A5_ConvHistory_Pers"]),
        ("T09_A6_Full_Pers_Density", LOCKED_ARMS["A6_Pers_Density"]),
        ("T10_A6_minus_Burden", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["B"]]),
        ("T11_A6_minus_Count", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["C"]]),
        ("T12_A6_minus_Recency", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["R"]]),
        ("T13_A6_minus_LastDur", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["D"]]),
        ("T14_A6_minus_LongestShare", [c for c in LOCKED_ARMS["A6_Pers_Density"] if c not in FEATURE_FAMILIES["L"]]),
        ("T15_A6_minus_TermHistory_A4", LOCKED_ARMS["A4_ConvHistory_Density"]),
        ("T16_A6_minus_Density_A5", LOCKED_ARMS["A5_ConvHistory_Pers"]),
        ("T17_Recency_plus_Prior", FEATURE_FAMILIES["R"] + FEATURE_FAMILIES["T"]),
        ("T18_Burden_plus_Prior", FEATURE_FAMILIES["B"] + FEATURE_FAMILIES["T"]),
        ("T19_SingleFeatures_BestCheck", ["eb_prior_prob_60m", "w6h_burden", "w6h_density_fill"]),
    ]
    targ_rows = []
    for mname in ["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"]:
        base_auc = None
        for tname, cols in targeted_specs:
            ma, mb, aucs, bris = eval_loco_and_zen(df_strict, mname, cols)
            if tname == "T09_A6_Full_Pers_Density":
                base_auc = ma
            targ_rows.append({
                "model": mname, "ablation_id": tname, "eval_type": "ablation",
                "n_features": len(cols), "loco_macro_auroc": ma, "loco_macro_brier": mb,
                "auroc_IRIDIA": aucs["IRIDIA"], "auroc_LTAFDB": aucs["LTAFDB"],
                "auroc_SHDB": aucs["SHDB"], "auroc_ZENODO": aucs["ZENODO"],
            })
        # Permutation importance of each family on held-out LOCO folds of A6 (seed=2026)
        rng = np.random.default_rng(2026)
        cols_a6 = LOCKED_ARMS["A6_Pers_Density"]
        st_by_coh = {
            c_te: fit_model_state(mname, df_strict[df_strict["cohort"] != c_te].reset_index(drop=True), cols_a6, seed=2026, device="cuda")
            for c_te in COHORTS
        }
        te_base_by_coh = {c_te: df_strict[df_strict["cohort"] == c_te].reset_index(drop=True) for c_te in COHORTS}
        for fam in FAMILY_ORDER:
            fcols = FEATURE_FAMILIES[fam]
            p_aucs = []
            for rep in range(10):
                fold_aucs = []
                for c_te in COHORTS:
                    te = te_base_by_coh[c_te].copy()
                    st = st_by_coh[c_te]
                    perm_idx = rng.permutation(len(te))
                    for fc in fcols:
                        if fc != "eb_prior_prob_60m":
                            te[fc] = te[fc].to_numpy()[perm_idx]
                        else:
                            # Permute EB inputs consistently
                            pass
                    if fam == "T":
                        for tc in ["f4_n_prior_resolved_60m", "f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]:
                            te[tc] = te[tc].to_numpy()[perm_idx]
                    p_te, _ = predict_model_state(st, te)
                    _, yh, wip = compute_ipcw_weights(np.maximum(te["remaining_sec"].to_numpy(float), 1e-3), te["terminated"].to_numpy(int), HORIZON)
                    m = wip > 0
                    a_p, _ = fast_weighted_auroc_brier(yh[m], wip[m], p_te[m])
                    fold_aucs.append(a_p)
                p_aucs.append(float(np.mean(fold_aucs)))
            targ_rows.append({
                "model": mname, "ablation_id": f"PERM_IMP_{fam}", "eval_type": "permutation_drop_from_A6",
                "n_features": len(fcols), "loco_macro_auroc": float(np.mean(p_aucs)),
                "delta_from_A6": float(np.mean(p_aucs) - base_auc),
            })

    targ_df = pd.DataFrame(targ_rows)
    targ_df.to_csv(RES / "targeted_feature_ablations.csv", index=False)
    targ_df.to_csv(RES_ABL / "targeted_feature_ablations.csv", index=False)

    # 3. Termination-History (T) Component Decomposition
    print("Stage V.3: Running termination-history component decomposition...", flush=True)
    t_specs = [
        ("T_none_A3", LOCKED_ARMS["A3_ConvHistory"]),
        ("T_only_resolved_count", LOCKED_ARMS["A3_ConvHistory"] + ["f4_n_prior_resolved_60m"]),
        ("T_only_term_count", LOCKED_ARMS["A3_ConvHistory"] + ["f4_n_prior_term_60m"]),
        ("T_only_nonterm_count", LOCKED_ARMS["A3_ConvHistory"] + ["f4_n_prior_nonterm_60m"]),
        ("T_term_plus_nonterm_counts", LOCKED_ARMS["A3_ConvHistory"] + ["f4_n_prior_term_60m", "f4_n_prior_nonterm_60m"]),
        ("T_only_raw_rate_fill", LOCKED_ARMS["A3_ConvHistory"] + ["f4_raw_rate_fill"]),
        ("T_only_eb_prob", LOCKED_ARMS["A3_ConvHistory"] + ["eb_prior_prob_60m"]),
        ("T_resolved_plus_eb_prob", LOCKED_ARMS["A3_ConvHistory"] + ["f4_n_prior_resolved_60m", "eb_prior_prob_60m"]),
        ("T_log1p_counts", LOCKED_ARMS["A3_ConvHistory"] + ["f4_log1p_resolved", "f4_log1p_term", "f4_log1p_nonterm", "eb_prior_prob_60m"]),
        ("T_full_A5", LOCKED_ARMS["A5_ConvHistory_Pers"]),
    ]
    decomp_rows = []
    for mname in ["M03_RegDiscreteLogit", "M14_LightGBM_Discrete", "M17_LogisticHazard"]:
        for sname, cols in t_specs:
            ma, mb, aucs, bris = eval_loco_and_zen(df_strict, mname, cols)
            decomp_rows.append({
                "model": mname, "t_variant": sname, "n_features": len(cols),
                "loco_macro_auroc": ma, "loco_macro_brier": mb,
                "auroc_IRIDIA": aucs["IRIDIA"], "auroc_LTAFDB": aucs["LTAFDB"],
                "auroc_SHDB": aucs["SHDB"], "auroc_ZENODO": aucs["ZENODO"],
            })
    dec_df = pd.DataFrame(decomp_rows)
    dec_df.to_csv(RES / "termination_history_decomposition.csv", index=False)
    dec_df.to_csv(RES_ABL / "termination_history_decomposition.csv", index=False)

    # 4. Density-Availability Ablation
    print("Stage V.4: Running density-availability ablation...", flush=True)
    avail_rows = []
    strata_defs = [
        ("Full_Cohort_n734", df_strict),
        ("Defined_Density_Only_n553", df_strict[df_strict["w6h_density"].notna()].reset_index(drop=True)),
        ("Zero_Burden_or_Missing_n181", df_strict[df_strict["w6h_density"].isna()].reset_index(drop=True)),
    ]
    for slbl, df_sub in strata_defs:
        for mname in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
            for arm in ["A3_ConvHistory", "A4_ConvHistory_Density", "A5_ConvHistory_Pers", "A6_Pers_Density"]:
                cols = list(LOCKED_ARMS[arm])
                if slbl == "Full_Cohort_n734" and arm in ("A4_ConvHistory_Density", "A6_Pers_Density"):
                    # Compare standard vs explicit missingness indicator
                    for ind_lbl, c_use in [("without_def_indicator", cols), ("with_has_defined_density", cols + ["has_defined_density"])]:
                        ma, mb, aucs, bris = eval_loco_and_zen(df_sub, mname, c_use)
                        avail_rows.append({"stratum": slbl, "indicator_mode": ind_lbl, "model": mname, "arm": arm, "n_episodes": len(df_sub), "n_patients": int(df_sub["patient_id"].nunique()), "loco_macro_auroc": ma, "loco_macro_brier": mb, "auroc_ZENODO": aucs["ZENODO"]})
                else:
                    ma, mb, aucs, bris = eval_loco_and_zen(df_sub, mname, cols)
                    avail_rows.append({"stratum": slbl, "indicator_mode": "standard", "model": mname, "arm": arm, "n_episodes": len(df_sub), "n_patients": int(df_sub["patient_id"].nunique()), "loco_macro_auroc": ma, "loco_macro_brier": mb, "auroc_ZENODO": aucs["ZENODO"]})
    av_df = pd.DataFrame(avail_rows)
    av_df.to_csv(RES / "density_availability_ablation.csv", index=False)
    av_df.to_csv(RES_ABL / "density_availability_ablation.csv", index=False)

    print("\n=== TOP 10 FEATURE-FAMILY SUBSETS BY 4-COHORT LOCO MACRO AUROC (M17 & M03_Reg) ===")
    for m in ["M03_RegDiscreteLogit", "M17_LogisticHazard"]:
        print(f"--- {m} ---")
        print(sub_df[sub_df["model"] == m].sort_values("loco_macro_auroc", ascending=False).head(8)[["family_subset", "n_families", "loco_macro_auroc", "loco_auroc_ZENODO", "mean_50part_auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
