# DYNAMIC-PERSIST-AF — Recency-Weighted Bayesian Frailty Report

**Directory:** `experiments/dynamic_persist_af/`  
**Cohort:** Frozen `618`-episode, `201`-patient cohort (`personalized_episodes.parquet`), evaluated with identical target episodes, split-isolated IPCW weights, and causal prediction timestamps (`offset_sec <= onset_sec`).  
**Preservation:** Frozen HRS 2027 abstract, figures, and all prior directories remain untouched.

---

## 1. Decision Against Prespecified Acceptance Criteria

| Criterion | Result (`Arm D` / `Arm D6h` vs `Arm C`) | Verdict |
| --- | --- | --- |
| Paired LOCO IPCW Brier improvement | `Arm D`: `+0.0009` (`[-0.0019, +0.0035]`); `Arm D6h`: `+0.0011` (`[-0.0011, +0.0033]`) | **Not met** (Static `Arm C` has lowest Brier `0.1915`) |
| Patient-weighted LOCO improvement | `Arm D` `AUROC_pw = 0.6734` vs `Arm C` `0.6691`; `Brier_pw = 0.2318` vs `0.2326` | Marginal/inconclusive |
| Monotonic half-life interpretability | `LOCO Brier` improves monotonically as $t_{1/2} \to \infty$ (`0.1954` at `1h` $\to$ `0.1915` at $\infty$) | **Favors static frailty** |
| Incremental density after dynamic adaptation | `Arm E (+Abs)`: `-0.0267`; `Arm F (+Rel)`: `-0.0192`; `Arm G (+Interact)`: `-0.0256` | **No incremental value** |

**Recommendation:** **Retain the existing static Gamma-frailty model (`Arm C`)** for the primary study and HRS 2027 abstract. Do not adopt recency-weighted frailty as a replacement.

---

## 2. Main Results (LOCO Equal-Cohort Macro & 5-Fold Patient CV)

| Split | Arm | AUROC (EW) | IPCW Brier (EW) | AUROC (PW) | IPCW Brier (PW) |
| --- | --- | --- | --- | --- | --- |
| `LOCO` | `Arm A (Ordinary PE)` | `0.6688` | `0.2069` | `0.6395` | `0.2605` |
| `LOCO` | `Arm B (Prior-only)` | `0.6293` | `0.2278` | `0.5957` | `0.2457` |
| `LOCO` | `Arm C (Static Posterior)` | `0.7141` | **`0.1915`** | `0.6691` | `0.2326` |
| `LOCO` | `Arm D (Dynamic Nested HL)` | `0.7147` | `0.1924` | `0.6734` | `0.2318` |
| `LOCO` | `Arm D6h (Dynamic Fixed 6h)` | `0.7086` | `0.1927` | `0.6665` | `0.2325` |
| `LOCO` | `Arm E (D + Abs Density)` | `0.6879` | `0.1946` | `0.6442` | `0.2378` |
| `LOCO` | `Arm F (D + Rel Density)` | `0.6954` | `0.1924` | `0.6551` | `0.2322` |
| `LOCO` | `Arm G (D + Interaction)` | `0.6891` | `0.1964` | `0.6440` | `0.2347` |
| `5-Fold CV` | `Arm C (Static Posterior)` | `0.8184` | `0.1710` | `0.7244` | `0.1919` |
| `5-Fold CV` | `Arm D (Dynamic Nested HL)` | `0.8126` | `0.1732` | `0.7205` | `0.1919` |

---

## 3. Clinical Interpretation

- **Accumulated history outperforms short-term recency discounting:** Across Holter monitoring timescales (`~24–48 h`), weighting all prior sustained AF episodes equally (`Arm C`, $\tau = \infty$) yields the lowest probabilistic prediction error (`Brier = 0.1915`), whereas aggressive recency discounting (`1–6 h` half-life) discards useful historical evidence and degrades Brier monotonically (`0.1954` at `1 h` $\to$ `0.1927` at `6 h` $\to$ `0.1915` at $\infty$).
- **AF density remains uninformative even after dynamic adaptation or interaction modeling:** Neither absolute density (`Arm E`), relative density (`Arm F`), nor a regularized density $\times$ dynamic-propensity interaction (`Arm G`) improves LOCO AUROC or IPCW Brier beyond `Arm D`.

---

## 4. Deliverables

- `01_run_dynamic_persist_af.py`
- `dynamic_persist_af_metrics.csv`
- `dynamic_persist_af_contrasts.csv`
- `dynamic_persist_af_cohort_and_transfer.csv`
- `dynamic_persist_af_halflife_sweep.csv`
- `DYNAMIC_PERSIST_AF_REPORT.md`
- `SHA256SUMS`
