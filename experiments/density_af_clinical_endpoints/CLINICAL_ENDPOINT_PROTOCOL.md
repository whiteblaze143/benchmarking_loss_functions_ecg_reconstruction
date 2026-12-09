# DENSITY-AF Clinical Endpoint Extension — Prespecified Protocol

**Directory:** `experiments/density_af_clinical_endpoints/`  
**Freeze Status:** Protocol and endpoint definitions frozen **prior** to evaluating density–outcome associations. All existing HRS 2027 abstracts, central figures, models, and V1.1 audit outputs are preserved untouched.

---

## 1. Primary Clinical Question

> Does preceding 6-hour Charitos AF density characterize **subsequent 6-hour cumulative AF exposure** and **durable rhythm recovery** beyond conventional AF burden and prior episode history?

## 2. Literature Grounding & Transferability Caveats

1. **CIRCA-DOSE (Andrade et al., *Eur Heart J* 2023; doi:10.1093/eurheartj/ehac692):** Post-ablation AF recurrences `>1 h` and burden `>0.1%` were associated with higher ED visits, hospitalizations, and repeat ablation. *Caveat:* Derived from longitudinal post-ablation ILR monitoring; 6-h Holter burden is NOT equivalent to long-term post-ablation burden and cannot be used to claim clinical event or healthcare-utilization risk.
2. **Heart 2024 (PubMed 38944418):** Longer AF episodes associate with cardioversion/ablation, whereas episode frequency, burden, and symptoms show distinct patterns.
3. **AFA-ARC Consensus (HRS-endorsed, Oct 2026; PubMed 42808156):** Recommends a `6-minute` AF/AFL/AT threshold for continuous monitoring in ablation trials and recognizes arrhythmia burden as a core effectiveness component. *Caveat:* Our Holter cohorts lack longitudinal post-ablation follow-up; 30-s vs 6-min discordance measures rhythm-definition sensitivity, not treatment efficacy.
4. **ESC/EHRA (2025), Spitaler et al. (*Heart Rhythm* 2026), Henriksson et al. (*IEEE TBME* 2021), Rosman et al. (*Eur Heart J* 2026):** Establish AF burden/entrenchment/density measurement principles.

## 3. Prespecified Populations & Endpoints

- **Primary Landmark Population (Active-AF at 6-min Landmark):** Known-onset harmonized AF runs (`runs_g0.parquet`) with `dur_sec > 360 s`, `full_6h_preonset == True`, **actual annotated `AF` state at `t_L = onset_sec + 360 s`** (excluding the 3 `nonAF`-at-landmark LTAFDB exceptions), and **complete 6-h known-rhythm follow-up** `[t_L, t_L + 21600 s)` (`unknown_future_sec == 0`).
- **Primary Endpoint:** Six-hour subsequent cumulative raw occupied AF duration $A_{\text{future}}(6\text{h}) = \int_{t_L}^{t_L + 21600} I_{\text{AF}}(u)\,du$ (in minutes, `[0, 360]`) and burden $B_{\text{future}}(6\text{h}) = A_{\text{future}}(6\text{h}) / 21600$.
  - **Decomposition:** $A_{\text{future}} = A_{\text{index\_remaining}} + A_{\text{recurrent}}$.
  - **Horizons:** Primary `6 h`; sensitivities `1 h`, `3 h` (and `12 h` only if patient support is sufficient).
- **Secondary Endpoint 1 — Sustained AF Reinitiation (`offset`-landmarked):** From genuine observed AF offsets (`adjacent_post == nonAF`) with complete 6-h follow-up: time to any AF onset, `>=6 min` uninterrupted AF, and `>1 h` uninterrupted AF.
- **Secondary Endpoint 2 — Durable Rhythm Recovery:**
  - `8A` **Durable non-AF** (all 3 cohorts): `>=60 min` continuous known `nonAF` after offset (sensitivities: `30 min`, `6 h`); plus fixed-landmark composite `recovery achieved within 6h` (`60 min` AF-free interval completely observed within `[t_L, t_L + 6h)`).
  - `8B` **Durable confirmed sinus** (`SHDB` + `LTAFDB` only): `>=60 min` continuous `CONFIRMED_SINUS_N` / `SINUS_BRADYCARDIA`, explicitly distinguishing competing atrial/ventricular transitions.
- **Secondary Endpoint 3 — Prolonged Subsequent AF (`>1 h`):** Ongoing index episode or newly initiated later AF episode reaching `>1 h` within `[t_L, t_L + 6h)`.
- **Feasibility Screen:** Flag endpoints with `<50` patients or binary outcomes with `<20` patients in either class.
