"""HRS candidate copy, character-count verification and investigator response."""
from pathlib import Path
import pandas as pd
from common import BASE,OUT

REPORT=BASE/'reports'
A_TITLE='Does Preceding Atrial Fibrillation Density Identify Episodes Less Likely to Terminate?'
B_TITLE='Preceding Atrial Fibrillation Density and Episode Termination Across Independent ECG Cohorts'
C_TITLE='Does the Duration of Rhythm Monitoring Change the Association of AF Density With Subsequent Termination?'

A_SHORT='''Background: AF burden measures the proportion of time in atrial fibrillation (AF). AF density quantifies its temporal clustering. At equivalent burden, the relationship between density and subsequent episode persistence is uncertain.
Objective: To determine whether preceding AF density adds information about subsequent AF termination beyond burden and episode history.
Methods: We analyzed 349 ECG recordings from 329 patients in three Holter cohorts (IRIDIA-AF, LTAFDB and SHDB-AF). Burden and density were measured over six hours of known rhythm before observed AF onset, including AF runs shorter than six minutes. Index episodes lasting >6 minutes were followed from minute six until annotated non-AF or censoring at unknown rhythm or recording end. Cohort-stratified Cox models adjusted for burden, then preceding run count, previous episode duration, recency and longest-run share. Patient resampling estimated paired probability differences within the subsequent hour.
Results: Of 618 eligible episodes (201 patients), 452 (106 patients) had defined density. At density 0.50 and 0.90, burden-adjusted termination probabilities by onset minute 66 were 74.0% and 66.4% (difference −7.6 percentage points, 95% CI −14.4 to 0.4). After adding episode history, the difference was 4.7 points (−3.9 to 13.3). The within-patient association varied by cohort. Excluding single-run histories attenuated the association. The contrast remained similar in 261 episodes with empirical and mathematical support.
Conclusion: Greater preceding AF density tended to accompany longer subsequent episodes at comparable burden. Its incremental information beyond conventional history remains uncertain.'''
A_EXTRA=''' The full-follow-up hazard ratio (HR) per 0.10 higher density was 0.946 (clustered 95% CI 0.899–0.996), with a patient-refitting interval including one. After conventional history adjustment the HR was 1.039 (0.964–1.119). At density 0.90 versus 0.50, the adjusted restricted mean remaining AF duration over the next hour differed by 4.3 minutes (−0.3 to 7.8). The one-hour-from-onset sensitivity gave similar results. Adding density to episode history did not consistently improve held-out prediction. Between-patient and within-patient HRs were 0.844 (0.772–0.922) and 1.076 (1.015–1.140). Excluding LTAFDB reduced the within-patient estimate to 0.999. The shift in modeled contrast after history adjustment was +12.3 points (6.5–18.1).'''
B_SHORT='''Background: Atrial fibrillation (AF) density describes temporal clustering at a given AF burden. Its association with subsequent episode persistence requires independent-cohort assessment.
Objective: To examine termination at comparable preceding AF burden and the consistency of the association across cohorts.
Methods: Three Holter cohorts (IRIDIA-AF, LTAFDB and SHDB-AF) comprised 349 recordings from 329 patients. Burden and density were measured in six hours before observed AF onset, including all annotated earlier AF runs. Episodes lasting >6 minutes entered follow-up at minute six until a transition to annotated non-AF or censoring at unknown rhythm or recording end. Cohort-stratified Cox models adjusted for burden, then run count, prior duration, recency and longest-run share. A previously examined independent Vilnius cohort was assessed separately. Patients were resampled for paired probability intervals.
Results: Density was defined for 452 of 618 eligible Holter episodes (106 of 201 patients). At density 0.50 and 0.90, burden-adjusted termination probabilities by minute 66 were 74.0% and 66.4% (difference −7.6 points, 95% CI −14.4 to 0.4). The density HR per 0.10 was 0.946 (0.899–0.996), and 1.039 (0.964–1.119) after history adjustment. Vilnius (39 monitored patients; 116 episodes from 16 eligible patients; 101 density-defined episodes from 11 patients) gave HRs of 0.882 (0.734–1.061) and 0.964 (0.812–1.143), respectively.
Conclusion: The inverse burden-adjusted association was directionally consistent, with limited external precision. Independent information beyond preceding episode history remains uncertain.'''
B_EXTRA=''' The external estimated probability difference across the same densities was −12.6 percentage points (patient-refit 95% CI −31.8 to 4.1). Three Vilnius patients contributed 73% of density-defined episodes. The paired probability difference after conventional history adjustment was uncertain in both populations. Between-patient and within-patient density associations had opposite directions in the Holter cohorts, and the within-patient result attenuated when LTAFDB was removed. In held-out Holter cohorts, density added modest discrimination over burden for one survival model but neither model consistently improved when density was added to conventional episode history. The external patients had previously examined outcomes.'''
C_SHORT='''Background: AF density describes temporal clustering of atrial fibrillation (AF) within a specified observation period. Longer monitoring may improve the measurement of clustering, but its prognostic contribution is uncertain.
Objective: To compare six-hour and multiday AF density measured before subsequent AF episodes in the same patients and episodes.
Methods: The reference study used three Holter cohorts (329 monitored patients). A retrospective independent Vilnius cohort (39 monitored patients) enabled longer-window assessment. Histories included all preceding annotated AF runs and ended at observed index onset. Episodes lasting >6 minutes were followed from minute six until annotated non-AF or censoring at unknown rhythm or recording end. Cox models adjusted for AF burden, then run count, prior duration, recency and longest-run share. Six- and 24-hour histories were compared on identical episodes with ≥95% interpretable rhythm; the prediction horizon was 60 minutes after eligibility. Patients were resampled for paired intervals.
Results: Strict six-hour density was defined for 452 Holter episodes (106 patients) and 101 Vilnius episodes (11 patients). The relaxed matched six-/24-hour Vilnius sample comprised 138 episodes from 13 patients. Burden-adjusted HRs per 0.10 density were 0.906 and 0.883, respectively. Density ceiling frequency decreased from 13.0% to 4.3%. The paired difference between separately fitted log HRs was −0.025 (95% CI −0.230 to 0.113). After history adjustment the difference was −0.031 (−0.310 to 0.068).
Conclusion: Longer recordings increased the available measurement range, but the association and prediction results did not establish 24-hour density as superior to six-hour density.'''
C_EXTRA=''' Strict eligibility decreased substantially with increasing window duration; only a few patients contributed strictly observed multiday histories. The joint model containing both burdens and densities estimated a distinct conditional coefficient difference (−0.111, 95% CI −0.342 to 0.011). Longer windows were explored after previous outcome examination, and the observed effects were sensitive to rhythm coverage and patient composition. These data support six hours as the reference window, with longer windows as exploratory sensitivity analyses. The standardized probability contrast for density 0.90 versus 0.50 was approximately 4.2 percentage points more negative at 24 hours than at six hours (95% CI −30.4 to +7.8), compatible with no difference.'''


def add_results(short,extra):return short.replace('\nConclusion:',extra+'\nConclusion:')


def main():
    captions=['Illustrative equal-burden histories and modeled termination probability (95% patient-bootstrap bands).','Termination probabilities in Holter and Vilnius (95% patient-bootstrap bands).','Paired log HR differences for 24 versus 6 hours (95% patient-bootstrap intervals).']
    rows=[]
    for letter,title,short,extra,caption in zip('ABC',[A_TITLE,B_TITLE,C_TITLE],[A_SHORT,B_SHORT,C_SHORT],[A_EXTRA,B_EXTRA,C_EXTRA],captions):
        long=add_results(short,extra)
        for version,body,cap in [('TEXT',long,''),('FIGURE',short,caption)]:
            combined=body+('\nFigure caption: '+cap if cap else '')
            count=len(combined);bound=2500 if version=='TEXT' else 1940
            if count>bound:raise ValueError(f'{letter} {version} exceeds {bound}: {count}')
            path=REPORT/f'HRS_{letter}_{version}.txt';path.write_text(title+'\n\n'+combined+'\n')
            rows.append(dict(candidate=letter,version=version,title_characters=len(title),body_and_caption_characters=count,limit=bound,figure=f'../figures/HRS_{letter}_300dpi.png' if cap else ''))
    pd.DataFrame(rows).to_csv(OUT/'hrs_character_counts.csv',index=False)
    (REPORT/'HRS_SUBMISSION_GUIDANCE.md').write_text('''# HRS candidates and submission format

A is the preferred primary candidate. B adds the retrospective Vilnius assessment. C is a temporal-scale exploratory candidate. Each is available as text-only and figure-compatible plain text, with corresponding PDF/SVG, 300 dpi and 600 dpi PNG figures. The original [Heart Rhythm Abstract 2027](https://docs.google.com/document/d/1roDinVUPre53OgTkZ1JwtVDasY6EhhO08UavdoGo9n4/edit) was reviewed through its Google Docs copy, which contained the earlier Holter draft. The connector returned no comment threads, so the four verbatim comments supplied in the objective are addressed in the separate response. The original file was not edited.

The [HRS 2027 submission guidelines](https://heartrhythm.com/sites/default/files/2026-11/HRS2027%20Abstract%20Submission%20Guidelines%20and%20Checklist.pdf) specify a 2,500-character body including spaces; the title is additional. Each uploaded image may deduct up to 560 characters, including separate caption text within the body allowance. The figure-compatible versions stay within 1,940 characters including the caption label. Upload the RGB 300 dpi PNG, subject to the portal's exact size-dependent calculation. PDF, SVG and 600 dpi are manuscript/editable archives. The [official extended deadline](https://heartrhythm.com/present) is December 20, 2026 at 11:59 PM ET. HRS requires authors to review and take responsibility for the abstract and limits generative-AI writing assistance to readability and language. The research evidence and draft require investigator review and approval before submission. No submission was made.

Character counts are in [the verified table](../results/hrs_character_counts.csv). Files use the five HRS section labels and omit the title from the counted body. The figure for A is the two-panel illustration; a minute-60 alternative is available. B compares separate populations. C presents the direct matched coefficient contrast.
''')
    (REPORT/'TONY_TANG_POINT_BY_POINT_RESPONSE.md').write_text('''# Response to Dr. Anthony Tang

> Why are they censored? Noise? Censored at 1 hour?

When an AF episode is still present as the recording ends or rhythm becomes unknown, we do not observe its termination. Its last observed AF time is the censoring time. We fit the full observed episode duration for the primary Cox analysis and additionally examine termination by one hour. Episodes censored before the one-hour endpoint have unknown endpoint status. The original horizon was 60 minutes after the six-minute landmark (minute 66 from onset). We also assessed minute 60 from onset (54 remaining minutes). The conclusions are comparable. In the three Holter cohorts, 559 of 618 eligible episodes terminated during observed follow-up, and 59 ended at recording boundaries. Nine density-defined episodes were censored before the original 60-minute residual outcome.

> What does this mean?

We quantify the arrangement of AF during the six hours immediately before a new observed episode. Burden is total AF time divided by six hours. Density quantifies whether that AF time is concentrated in a small part of the window. Only observed AF episodes lasting strictly longer than six minutes are included in follow-up, but shorter episodes are included in the preceding history. Figure A illustrates two histories with exactly six 10-minute runs and identical burden. The production density calculation gives approximately 0.17 and 0.97 because of their different spacing. The subsequent episode contributes no historical AF time.

> Do you mean, higher AF density is correlated with reduced likelihood of termination? Or AF density is negatively correlated with AF termination within one hour? Do you have a plot of AF density before AF and termination time?

The full-follow-up burden-adjusted hazard ratio is 0.946 per 0.10 higher density. The model predicts 74.0% termination at density 0.50 versus 66.4% at 0.90 within the hour after eligibility. The −7.6-percentage-point paired 95% interval is −14.4 to +0.4. At minute 60 from onset the difference is similar. With conventional history adjustment, the modeled difference is +4.7 points (−3.9 to +13.3). A [cohort-specific pre-onset density vs subsequent AF duration plot](../figures/FIG3_DENSITY_AND_TERMINATION_TIME.pdf), [adjusted probability plot](../figures/FIG2_ADJUSTED_TERMINATION_PROBABILITY.pdf) and [survival curves](../figures/FIG_S2_KM_DENSITY.pdf) are included. The estimated remaining duration over the first hour differs by 4.3 minutes (95% interval −0.3 to 7.8). Only 261 episodes from 44 patients supported both values after intersecting burden, run count and longest-share strata with the mathematical lower bound. At density 0.50, about 32% of observations would violate that bound if their longest-run share were held fixed. The burden-adjusted within-support difference was −7.65 points (−14.57 to +0.43), similar to the full estimate. History adjustment shifted the paired model contrast by +12.3 points (6.5–18.1). We cannot conclude a robust independent effect.

> What are the prior episode characteristics?

They include the count of AF runs in the preceding six hours, observed duration of the immediately preceding AF episode, time since its end within the window, and the proportion of historical AF time attributable to the longest run. Previous episode termination outcomes are an additional predictor in the secondary survival benchmark and are counted only when already resolved. Run frequency and longest-run share account for the largest changes in the density coefficient under progressive statistical adjustment. The association is attenuated when evaluated beyond these variables.

## Additional email questions

The primary lookback ends at onset, never at the six-minute landmark. An index run ending exactly at six minutes is excluded; a previous shorter run is retained. Historical AF burden and density use the same chronological six-hour duration under strict coverage. Density is undefined when there is no AF or continuous AF across the window. In the reference sample the zero-burden histories had a substantially lower observed one-hour termination probability, 20.1% versus 70.1% for density-defined histories, and commonly belonged to the first eligible episode. This difference may reflect patient and recording selection. The Vilnius cohort reproduces the direction of the overall burden-adjusted association but involves 11 density-defined patients, with three supplying 73% of the episodes. A matched comparison of six and 24 hours does not establish that 24 hours improves prognosis. The six-hour reference remains clinically and statistically appropriate as the primary investigation. Annotated cessation alone cannot establish sinus restoration, spontaneous conversion or cardioversion status.
''')
    (REPORT/'EMAIL_TO_CHRIS_DRAFT.md').write_text('''# Draft email to Chris (not sent)

Hi Chris,

We revised the analysis to focus directly on whether the timing of prior AF matters at the same AF burden. For each new episode lasting beyond six minutes, we measure burden and density during the six hours before onset, then follow the episode from minute six to annotated AF termination or censoring.

Across the three Holter datasets, 452 episodes from 106 patients had defined density. The burden-adjusted model estimated 74.0% termination within the subsequent hour at density 0.50 and 66.4% at 0.90. The paired difference was −7.6 percentage points (95% CI −14.4 to 0.4), and it attenuated after accounting for preceding episode count, duration, recency and longest-run share. The direct duration plot and the minute-60 sensitivity give a similar interpretation.

The Vilnius cohort showed a directionally similar burden-adjusted association, but only 11 patients had defined density. The matched six- versus 24-hour comparison did not establish a stronger independent relationship at 24 hours.

I suggest retaining the three-Holter analysis as the primary abstract, emphasizing the estimated absolute probability difference and its uncertainty. The figures and separate Vilnius assessment are ready for your review.

Mithun
''')


if __name__=='__main__':main()
