# Medication listings in Zenodo v6 and SHDB-AF

The parser processes both Zenodo medication columns and the three structured SHDB medication fields. It uses explicit spelling aliases and regulator-verified brand mappings. Rytmonorm is propafenone, Alotendin contains bisoprolol and amlodipine, Xarelto is rivaroxaban, and Medrol is methylprednisolone. [Dutch Medicines Evaluation Board](https://www.geneesmiddeleninformatiebank.nl/en/rvg12448) · [Lithuanian medicines regulator](https://vapris.vvkt.lt/vvkt-web/public/medications/view/36170) · [European Medicines Agency](https://www.ema.europa.eu/en/medicines/human/EPAR/xarelto) · [DailyMed](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=39d5270b-d957-4821-93d6-501b7b9f02d4)

The class flags use the ATC ingredient classification and the JCS/JHRS Vaughan Williams table for SHDB drugs. Bepridil is retained separately from conventional AV-nodal agents and is excluded from the Class I/III flag in this coding. Amlodipine does not contribute to the AV-nodal count. [ATC index](https://atcddd.fhi.no/atc_ddd_index/?code=C01BC&showdescription=yes) · [JCS/JHRS classification](https://www.jstage.jst.go.jp/article/circj/86/11/86_CJ-20-1212/_html/-char/en)

| Zenodo population | Patients | Class I/III | Beta-blocker | Verapamil |
| --- | ---: | ---: | ---: | ---: |
| All workbook subjects | 39 | 24 | 26 | 2 |
| Rolling 48-hour density | 16 | 10 | 9 | 1 |
| Fixed 48-hour baseline | 11 | 9 | 8 | 1 |

The workbook counts were 13 propafenone, nine amiodarone, and two flecainide listings by patient. Two patients had propafenone marked for as-needed use or rhythm restoration. In SHDB's strict six-hour sample, nine of 43 patients had a Class I/III listing and 13 had a beta-blocker listing. These are counts of documented listings. The denominators include records with unknown listing status.

The parser preserves decimal quantities, source-defined units, frequency, timing, half-tablet instructions, as-needed use, and rhythm-restoration wording. It leaves ambiguous combination doses unassigned and flags entries for review. The original text and participant-linked review tables are stored outside Git with owner-only file permissions. Public tables contain aggregate counts. The parser has yet to undergo clinical adjudication.

Medication listing timing and administration are unresolved. The endpoint remains the annotated AF-to-non-AF transition. Treatment-adjusted sensitivity models and investigation of drug-specific dose information remain pending.
