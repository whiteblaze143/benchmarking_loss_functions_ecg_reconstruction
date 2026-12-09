# Measurement Audit — Methods Provenance & Literature Grounding

**Date:** 2026-12-09  
**Directory:** `experiments/density_af_measurement_audit/` (all V1, V2, V2.1, PERSIST-AF, and PERSIST-AF V1.1 outputs preserved untouched)

## 1. Core Literature References & Operational Equations

1. **Charitos et al. (2012)** — *A Comprehensive Evaluation of Rhythm Monitoring Strategies for the Detection of Atrial Fibrillation Recurrence*, Circulation (`doi:10.1161/CIRCULATIONAHA.112.098079`; R repo `https://github.com/echaritos/AF-density`); **Charitos et al. (2013)**, Appl Cardiopulm Pathophysiol.
   - **Exact Formula:** $D_{\mathrm{AF}} = \frac{2 \int_0^1 |F(p;b) - p|\, dp}{1 - b}$, where $b = A / T \in (0, 1)$, $T(p;b)$ is the shortest contiguous observation interval anywhere in $[0, T]$ containing at least $pA$ units of AF, and $F(p;b) = T(p;b) / T$. Undefined when $b = 0$ or $b = 1$.
   - **Implementation Difference:** Author's original GitHub R script discretizes daily AF minutes (`1440`-minute/day vectors); our production `density_fast.py` evaluates exact continuous-time lower-envelope piecewise integration over arbitrary `[start_sec, end_sec)` spans. Both are compared directly in Experiment 3.

2. **Butkuvienė et al. (2024)** — *Characterization of Atrial Fibrillation Episode Patterns: A Comparative Study*, IEEE TBME (`pubmed:37418404`).
   - **Published AF Aggregation ($A_{\mathrm{agg}}$):** Measures temporal clustering of AF episodes via the empirical coefficient of variation / normalized dispersion of episode-to-episode concentration, distinct from Charitos $D_{\mathrm{AF}}$ (which integrates the shortest-span curve $F(p;b)$). We implement both normalized dispersion and inter-episode concentration comparators in Experiment 5 without conflating them with Charitos density.

3. **ESC/EHRA (2025)** — *Atrial fibrillation burden in clinical practice, research, and technology development* (`doi:10.1093/europace/euaf019`); **2024 ESC AF Guidelines** (`doi:10.1093/eurheartj/ehae176`); **2024 EHRA/HRS/APHRS/LAHRS Consensus** (`doi:10.1093/europace/euae043`).
   - Emphasizes that AF burden depends on monitoring duration, observation completeness, minimum episode duration (e.g., `30 s` clinical Holter threshold vs `>= 6 min` device/subclinical threshold), and temporal organization.

4. **Rosman et al. (2026a, 2026b)** — *Atrial fibrillation density as a biomarker for ischaemic stroke risk prediction*, EHJ (`doi:10.1093/eurheartj/ehag203`); *Measuring a moving target*, EHJ (`doi:10.1093/eurheartj/ehag549`).

5. **Spitaler et al. (2026)** — *Atrial fibrillation begets atrial fibrillation revisited: Early entrenchment of AF episodes*, Heart Rhythm (`doi:10.1016/j.hrthm.2026.10.019`).

6. **Henriksson et al. (2021)** (`doi:10.1109/TBME.2020.2995563`); **Saiz-Vivó et al. (2023)** (`doi:10.1007/s11517-022-02713-x`); **Wang, He & Schaubel (2020)** (`doi:10.1111/biom.13153`); **Loe et al. (2025, 2026)**.

## 2. Source Dataset Annotation Provenance

- **IRIDIA-AF (`v1.0.1`, `/data/mithunmanivannan/datasets/iridia_af_8405941_v1.0.1`):** `167` Holter recordings (`152` patients, `200 Hz`). Binary rhythm annotations (`AF` vs `NON_AF` unspecified) plus `CALIBRATION_PREFIX` (`UNKNOWN`). Does **not** distinguish sinus rhythm from organized atrial arrhythmias or ventricular ectopy.
- **SHDB-AF (`/data/mithunmanivannan/datasets/shdb_af`):** `98` Holter recordings (`93` patients, `200 Hz`). Multi-class beat/rhythm annotations (`AFIB`, `N`, `SBR`, `AB`, `SVTA`, `B`, `VT`, `AFL`, `AT`, `IVR`, `NOD`, `PAT`, `INITIAL_UNANNOTATED`).
- **LTAFDB (`v1.0.0`, `/data/mithunmanivannan/datasets/ltafdb_1.0.0_reference`):** `84` long-term Holter recordings (`84` patients, `128 Hz`). Multi-class rhythm annotations (`AFIB`, `N`, `SBR`, `AB`, `SVTA`, `B`, `VT`, `T`, `IVR`, `INITIAL_UNANNOTATED`, `UNCOVERED`).
