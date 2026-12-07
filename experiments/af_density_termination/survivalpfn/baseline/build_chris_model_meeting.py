"""Render the model-first ambulatory walkthrough from checked result tables."""
from pathlib import Path
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
PDF = ROOT / "reports/CHRIS_AMBULATORY_MEETING_FIGURES.pdf"
NAVY, TEAL, GRAY, LIGHT = "#163449", "#0b6570", "#435865", "#e9f2f4"
COHORTS = ["IRIDIA", "LTAFDB", "SHDB"]
NAMES = ["IRIDIA-AF", "LTAFDB", "SHDB-AF"]
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def page(title, takeaway):
    fig = plt.figure(figsize=(12.8,7.2), facecolor="white")
    fig.add_artist(Rectangle((0,.975),1,.025,transform=fig.transFigure,facecolor=TEAL))
    fig.text(.06,.875,title,fontsize=25,color=NAVY,weight="bold")
    fig.text(.06,.805,takeaway,fontsize=13,color=GRAY)
    return fig


def footer(fig, text):
    fig.text(.06,.065,"\n".join(textwrap.wrap(text,125)),fontsize=10.2,color=GRAY,va="bottom")


def table(fig, headers, rows, widths=None, fontsize=11, box=(.06,.20,.88,.52)):
    ax=fig.add_axes(box)
    ax.axis("off")
    t=ax.table(cellText=rows,colLabels=headers,cellLoc="left",colLoc="left",
               colWidths=widths,bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor("#d2dde1")
        cell.set_linewidth(.35)
        cell.set_facecolor(NAVY if i==0 else (LIGHT if i%2 else "white"))
        cell.set_text_props(color="white" if i==0 else NAVY,weight="bold" if i==0 or j==0 else "normal")


def paragraphs(fig, items, width=103, start=.70, step=.138):
    for i,(label,body) in enumerate(items):
        y=start-i*step
        fig.text(.06,y,label,fontsize=14,color=TEAL,weight="bold")
        fig.text(.06,y-.043,"\n".join(textwrap.wrap(body,width)),fontsize=12,color=NAVY,va="top")


def picture(fig, file, box=(.06,.15,.88,.60)):
    ax=fig.add_axes(box)
    ax.imshow(plt.imread(ROOT/"figures"/file))
    ax.axis("off")


def pair(a,b,digits=3):
    return f"{a:.{digits}f} → {b:.{digits}f}"


def change(r, metric="brier"):
    return f"{r['delta_'+metric]:+.4f} ({r[metric+'_lo']:+.4f}, {r[metric+'_hi']:+.4f})"


def timeline(fig):
    ax=fig.add_axes([.09,.2,.83,.54])
    ax.set(xlim=(-6.5,2.4),ylim=(-.33,3.38))
    ax.axis("off")
    for n,t in [(-6,"−6 h"),(0,"0"),(.5,"30 min"),(1,"60 min"),(1.5,"90 min"),(2,"120 min")]:
        ax.vlines(n,0,2.88,color="#d9e4e6",lw=1)
        ax.text(n,-.17,t,ha="center",fontsize=10)
    ax.annotate("",xy=(2.3,0),xytext=(-6.3,0),arrowprops=dict(arrowstyle="->",color=NAVY,lw=1.5))
    for left,right,y,label,color in [
        (-6,0,2.75,"Pre-onset: 6 hours before AF onset",TEAL),
        (-5.5,.5,2.02,"Recent: 6 hours ending 30 minutes after AF onset","#648593"),
        (0,1,1.27,"Prediction at onset  ·  ending by 60 min",TEAL),
        (.5,1.5,.54,"Prediction at 30 min  ·  ending by 90 min","#648593"),
    ]:
        ax.hlines(y,left,right,color=color,lw=7)
        ax.text((left+right)/2,y+.19,label,ha="center",fontsize=11,color=NAVY)



def observed_density_groups(data, hours, exposure):
    group = data[data.exposure.eq(exposure)]
    minutes_after_landmark = hours*60 - 30
    horizon = minutes_after_landmark*60
    ended = group.terminated & group.remaining.le(horizon)
    ongoing = group.remaining.gt(horizon)
    return group[ended], group[ongoing], int((~(ended | ongoing)).sum())


def observed_density_figure(data, horizons):
    fig=plt.figure(figsize=(12.8,7.2),facecolor="white")
    fig.add_artist(Rectangle((0,.975),1,.025,transform=fig.transFigure,facecolor=TEAL))
    fig.text(.065,.90,"AF density by observed duration of the current episode",
             fontsize=23,color=NAVY,weight="bold")
    fig.text(.065,.852,"All episodes had a known AF onset and were observed continuing beyond minute 30.",
             fontsize=12,color=GRAY)
    axes=fig.subplots(len(horizons),2,sharex=True,sharey=True,squeeze=False)
    fig.subplots_adjust(left=.10,right=.969,bottom=.17,top=.776,wspace=.135,hspace=.40)
    for row,hours in enumerate(horizons):
        endpoint="90 min" if hours==1.5 else f"{hours:g} h"
        for col,exposure in enumerate(("pre_onset","recent")):
            ax=axes[row,col]
            ended,ongoing,unknown=observed_density_groups(data,hours,exposure)
            window=("Pre-onset: 6 hours before AF onset" if col==0 else
                    "Recent: 6 hours ending 30 min after AF onset")
            ax.set_title(f"{window}\nOutcome cutoff: {endpoint} after AF onset",
                         fontsize=11,color=NAVY,pad=7,loc="left")
            for group,label,color,style in [
                (ended,f"Ended by cutoff  (n={len(ended)})","#9e452a","-"),
                (ongoing,f"Observed continuing beyond cutoff  (n={len(ongoing)})","#164767","--"),
            ]:
                scores=np.sort(group.density.to_numpy().clip(0,1))
                assert len(scores)>0
                ax.step(np.r_[0,scores,1],np.r_[0,np.arange(1,len(scores)+1)/len(scores),1],
                        where="post",color=color,ls=style,lw=2,label=label)
            ax.set(xlim=(0,1.02),ylim=(0,1.04),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.tick_params(labelsize=9)
            ax.legend(loc="upper left",frameon=False,fontsize=9,handlelength=2.75)
            ax.spines[["top","right"]].set_visible(False)
            ax.text(.99,.035,f"Indeterminate outcome: {unknown} omitted",transform=ax.transAxes,
                    ha="right",fontsize=8,color=GRAY,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.90,pad=1))
    fig.supxlabel("AF density in the stated six-hour window (0–1)",y=.119,fontsize=11,color=NAVY)
    fig.supylabel("Episodes in each curve with density at or below x",x=.025,fontsize=11,color=NAVY)
    footer(fig,"The pre-onset window contains none of the current episode. The recent window includes its first 30 minutes. n counts episodes. Eligibility can differ between windows.")
    return fig

def save(pdf,fig,n):
    pdf.savefig(fig)
    if os.environ.get("CHRIS_PREVIEW"):
        fig.savefig(Path(os.environ["CHRIS_PREVIEW"])/f"{n:02d}.png",dpi=80)
    plt.close(fig)


def main():
    prior=pd.read_csv(TABLES/"ambulatory_prior_episode_ablation.csv")
    landmark=pd.read_csv(TABLES/"ambulatory_prior_episode_landmark.csv")
    horizons=pd.read_csv(TABLES/"leave_one_cohort_out_ipcw_by_horizon.csv")
    longer=pd.read_csv(TABLES/"long_lookback_prediction.csv")
    within=pd.read_csv(TABLES/"long_lookback_24h_iridia_metrics.csv")
    subjects=pd.read_csv(TABLES/"chris_meeting_cohort_characteristics.csv")
    get=lambda x, model: x[x.model.eq(model)].set_index("cohort").loc[COHORTS]
    duration=get(prior,"last_duration")
    density=get(prior,"history_density")
    then_density=get(prior,"last_duration_density")
    with PdfPages(PDF) as pdf:
        f=page("Can prior AF history predict when the next episode ends?",
               "An ambulatory ECG study  ·  one AF episode is one observation")
        paragraphs(f,[
            ("The episode","One run of atrial fibrillation (AF) in the harmonized ECG annotations. The index run is the episode we forecast. Its onset is the first time assigned to that run."),
            ("The prediction","At the start of a new episode, estimate the probability that this same episode ends within one hour. A patient can contribute several episodes."),
            ("The outcome","Ended means the annotations show an offset by the cutoff. Continuing means the same episode is observed beyond it. If observation ends too soon, the outcome is indeterminate."),
            ("The starting point","We have three ambulatory cohorts with annotated rhythm. The model learns from rhythm history before onset, before the episode duration is known."),
        ])
        footer(f,"An offset is confirmed when the run ends inside observation and the next rhythm is known and outside AF. This does not require confirmed sinus rhythm or establish a spontaneous ending.")
        save(pdf,f,1)

        f=page("Three times to keep straight","Minute 0 is AF onset. The same episode is observed continuing beyond minute 30.")
        timeline(f)
        footer(f,"The axis shows time relative to AF onset. The lookback supplies the predictors. The prediction time marks when we make the forecast. The outcome cutoff marks when we check whether AF ended.")
        save(pdf,f,2)

        f=page("Exactly which rhythm goes in each window?",
               "Time is measured from the start of the episode being studied. The onset must be known.")
        table(f,["Label","Six-hour window","Does the index episode enter the measurement?"],[
            ["Pre-onset","6 h before onset to onset","Contains none of the current AF episode."],
            ["Recent","5½ h before onset to minute 30","Includes the first 30 minutes of the current AF episode."],
        ],[.27,.25,.48],box=(.06,.47,.88,.23))
        paragraphs(f,[
            ("What changes","Recent drops the oldest 30 minutes and adds the first 30 minutes of the current run. Both windows are six hours long."),
            ("Which analysis uses which","The main model at onset uses pre-onset history. The last-duration model at minute 30 reuses that same pre-onset history. The two-window density figure shows both windows separately."),
        ],start=.40,step=.14)
        footer(f,"An episode must be ongoing past minute 30 to enter a minute-30 analysis. A run ending at exactly minute 30 is ineligible for that analysis.")
        save(pdf,f,3)

        f=page("Exactly how the outcome label is assigned",
               "The endpoint is the first observed ending of this same annotated AF episode.")
        table(f,["Observed course","At onset: ends by minute 60?","At minute 30: ends by minute 90?"],[
            ["Ends at minute 20","Ended by cutoff","Ineligible at minute 30"],
            ["Ends at minute 60 exactly","Ended by cutoff","Ended by cutoff"],
            ["Ends at minute 70","Observed continuing beyond cutoff","Ended by cutoff"],
            ["AF observed beyond minute 90","Observed continuing beyond cutoff","Observed continuing beyond cutoff"],
            ["Still in AF when recording stops at minute 50","Indeterminate","Indeterminate"],
        ],[.42,.29,.29],box=(.06,.23,.88,.49))
        footer(f,"The figures use ended by cutoff, observed continuing beyond cutoff, and indeterminate. A known ending exactly at the cutoff counts as ended. Observation stopping exactly at the cutoff without a known ending is indeterminate.")
        save(pdf,f,4)

        f=page("What the model sees","All predictors for the onset model come from the six hours before the current episode starts.")
        table(f,["Input","Definition"],[
            ["AF burden","Minutes inside AF runs divided by the full window length."],
            ["Episode count","Count each separate AF run with any time inside the six hours."],
            ["Recency","Time from the last AF ending to the window end. Zero if AF is still ongoing."],
            ["AF density","How tightly the prior AF time is clustered, on a 0–1 scale."],
            ["Last completed duration","Length of the latest prior AF run with both boundaries observed inside the window."],
            ["Availability flag","Whether that run exists. Both arms of the last-duration comparison get this flag."],
        ],[.29,.71])
        footer(f,"Example: 30 minutes of AF in six hours is 8.3% burden. One uninterrupted run can give density 1. Several scattered runs can have the same burden and lower density.")
        save(pdf,f,5)

        f=page("Burden and density on a worked rhythm history",
               "Both examples use the six hours immediately before the episode being studied.")
        table(f,["Prior AF intervals","Burden","Count","Recency","Last duration","Density"],[
            ["240–230 and 40–20 min before onset","30 / 360 = 8.3%","2","20 min","20 min","0.616"],
            ["50–20 min before onset","30 / 360 = 8.3%","1","20 min","30 min","1.000"],
        ],[.34,.18,.08,.12,.15,.13],fontsize=10.5,box=(.06,.47,.88,.23))
        paragraphs(f,[
            ("How density is computed","For each fraction of AF time, find the shortest span containing it, including intervening gaps. Integrate the absolute difference from uniform spreading and normalize it."),
            ("When density is undefined","Require the full lookback to fit inside the recording, known rhythm throughout, and both AF time and non-AF time. A window with zero AF has zero burden and undefined density."),
        ],start=.40,step=.15)
        footer(f,"If a prior run starts 10 minutes before the window and ends 10 minutes inside it, count 10 minutes of AF and one run. The run began outside the window, so it does not supply last completed duration.")
        save(pdf,f,6)

        f=page("Who contributed the episodes?","349 annotated recordings from 329 people yielded 3,055 eligible episodes from 134 people.")
        table(f,["Main onset analysis",*NAMES],[
            ["Source recordings / people",*["{:d} / {:d}".format(r.source_records,r.source_patients) for r in subjects.itertuples()]],
            ["Eligible people / episodes",*["{:d} / {:,}".format(r.eligible_patients,r.episodes) for r in subjects.itertuples()]],
            ["Age, median (IQR)","73 (66–79)","Unavailable","72 (65.5–78.8)"],
            ["Female, n / available","19 / 44","Unavailable","17 / 42"],
            ["Ended by 1 h / continued / indeterminate",*[
                f"{r.ended_1h:,} / {r.ongoing_1h} / {r.unknown_1h}" for r in subjects.itertuples()]],
        ],[.40,.20,.20,.20],box=(.06,.25,.88,.43))
        footer(f,"Flow: 4,337 known starts → 3,308 with at least six hours recorded → 3,299 with known rhythm throughout → 3,055 with prior AF and calculable density. LTAFDB supplies 77% of eligible episodes.")
        save(pdf,f,7)

        f=page("How we tested the models","Use two cohorts for training and the third for testing. Repeat for each cohort.")
        paragraphs(f,[
            ("Three paired comparisons","Start with ordinary history. Add density. Separately, compare history with and without last duration, with the same availability flag in both. Then add density to the last-duration model."),
            ("AUROC measures ranking","How often an episode that ends receives a higher predicted ending probability than one that continues. Around 0.50 is chance ranking."),
            ("Brier score measures probability error","It averages squared differences between predicted probabilities and observed outcomes. Lower is better. Calibration asks whether the probabilities agree with the rates we observe."),
            ("Intervals and incomplete follow-up","We resample whole patients and refit models. Early recordings that stop before the outcome is known are handled with censoring weights in cohort comparisons."),
        ])
        footer(f,"Each comparison uses the same test episodes on both sides. All three cohorts informed the study. The frozen model has yet to be tested on a fresh cohort.")
        save(pdf,f,8)

        f=page("Read the model labels before reading the scores",
               "Each fitted logistic model outputs a probability between 0 and 1 for ending by the specified cutoff.")
        table(f,["Label used on result slides","Inputs"],[
            ["History","Burden, log(1 + count), and log(1 + recency in seconds)."],
            ["History + density","History plus the 0–1 density score."],
            ["History + flag","History plus whether a fully observed prior run is available."],
            ["+ Last duration","History + flag plus log(1 + last duration in seconds)."],
            ["Then add density","History + flag + last duration plus density."],
        ],[.33,.67],box=(.06,.22,.88,.49))
        footer(f,"Last duration is zero when unavailable, and the flag marks that case. A prior run must start inside the lookback and end before the index onset, with both boundaries known. Base in the minute-30 last-duration table means history + flag.")
        save(pdf,f,9)

        f=page("At onset, what improved the one-hour forecast?",
               "Adding the last episode’s duration lowered Brier score most clearly in IRIDIA-AF and SHDB-AF.")
        table(f,["Held-out cohort","History AUROC\n→ add density","History + flag AUROC\n→ add last duration","History + flag Brier\n→ add last duration"],
              [[label,pair(d.base_auc,d.model_auc),pair(v.base_auc,v.model_auc),
                pair(v.base_brier,v.model_brier,4)] for label,d,v in zip(NAMES,density.itertuples(),duration.itertuples())],
              [.24,.24,.26,.26],box=(.06,.33,.88,.32))
        footer(f,"IRIDIA-AF calibration: the mean predicted termination probability dropped from 90.1% to 83.1% after adding last duration. The observed rate was 67.4%.")
        save(pdf,f,10)

        f=page("How certain are the gains at onset?","Paired change in Brier score with 95% patient-refit intervals.")
        table(f,["Held-out cohort","Add last episode duration","Then add density"],[
            [label,change(duration.loc[c]),change(then_density.loc[c])]
            for c,label in zip(COHORTS,NAMES)], [.30,.35,.35],box=(.06,.32,.88,.33))
        footer(f,"Negative values favor the added feature. The separate original density-only increment over ordinary history was +0.008 pooled AUROC (95% interval −0.004 to +0.021).")
        save(pdf,f,11)

        f=page("Forecast farther from the start","Same six-hour history. Change the outcome cutoff and fit a separate model at each cutoff.")
        rows=[]
        for sec, label in [(360,"6 min"),(1800,"30 min"),(3600,"1 h"),(7200,"2 h")]:
            z=horizons[horizons.horizon_sec.eq(sec)]
            base=get(z,"history")
            aug=get(z,"history_density")
            rows.append([label,*[f"{pair(base.loc[c].auc_ipcw,aug.loc[c].auc_ipcw)}   ·   {int(base.loc[c].controls)}" for c in COHORTS]])
        table(f,["Time since onset",*NAMES],rows,[.21,.26,.27,.26],box=(.06,.27,.88,.42))
        footer(f,"Each cell is AUROC for History → History + density, followed by the number observed continuing beyond the cutoff. At six hours those counts were 8, 5, and 8. Six-hour model scores were withheld for sparse continuing outcomes.")
        save(pdf,f,12)

        f=page("Does density improve probability error over time?",
               "Held-out Brier score change after adding density at each forecast cutoff.")
        ax=f.add_axes([.13,.23,.74,.47])
        ax.axhline(0,color="#74838a",ls="--",lw=1)
        cutoffs=[360,1800,3600,7200]
        for cohort,label,color,marker in zip(COHORTS,NAMES,[TEAL,"#955a32","#56629c"],["o","s","^"]):
            z=horizons[horizons.cohort.eq(cohort)&horizons.horizon_sec.isin(cutoffs)]
            p=z.pivot(index="horizon_sec",columns="model",values="brier_ipcw").loc[cutoffs]
            ax.plot(range(4),p.history_density-p.history,marker=marker,color=color,label=label)
        ax.set(xticks=range(4),xticklabels=["6 min","30 min","1 h","2 h"],ylabel="Change in Brier score")
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,ncols=3,loc="lower center",bbox_to_anchor=(.50,-.20))
        footer(f,"Below zero favors adding density. These are point estimates. At one hour, all three original patient-refit Brier intervals included zero.")
        save(pdf,f,13)

        f=page("Collect more history before the start","Same one-hour outcome. Compare both history windows on the same eligible episodes.")
        rows=[]
        for hours, size in [(12,"1,900 / 105"),(18,"914 / 69")]:
            z=longer[(longer.study.eq(f"matched_6h_{hours}h"))&longer.baseline.eq("density_6h")&longer.model.eq(f"density_{hours}h")].set_index("cohort")
            rows.append([f"6 → {hours} h\n{size}",*[f"{r.delta_brier:+.4f}\n({r.brier_lo:+.3f}, {r.brier_hi:+.3f})" for r in z.loc[COHORTS].itertuples()]])
        z=within.query("study=='onset' and baseline=='density_6h' and model=='density_24h' and metric=='brier'").iloc[0]
        rows.append(["6 → 24 h\n44 / 13",f"{z.difference:+.4f}\n({z.ci_lo:+.3f}, {z.ci_hi:+.3f})","—","—"])
        table(f,["Lookback\nEpisodes / people",*NAMES],rows,[.25,.25,.25,.25],box=(.06,.28,.88,.43))
        footer(f,"Cells show change in Brier score with 95% intervals, for history plus density. Every interval includes zero. The 24-hour comparison was within IRIDIA-AF with patients held out one at a time. A dash means this comparison was not fitted for that cohort.")
        save(pdf,f,14)

        f=page("Update the forecast after AF has lasted 30 minutes",
               "Only episodes still ongoing at minute 30 can enter. The outcome is ending over the next hour.")
        rows=[]
        for label,r in zip(NAMES,get(landmark,"last_duration").itertuples()):
            rows.append([label,f"{r.episodes} / {r.patients}",pair(r.base_auc,r.model_auc),pair(r.base_brier,r.model_brier)])
        table(f,["Held-out cohort","Episodes / people","AUROC\nHistory + flag → + last duration","Brier\nHistory + flag → + last duration"],rows,[.25,.21,.27,.27],box=(.06,.30,.88,.35))
        footer(f,"196 episodes in 92 patients: 91 ended, 100 were observed continuing, 5 were indeterminate. The intervals for all paired AUROC and Brier changes included zero.")
        save(pdf,f,15)

        f=page("The 24-hour sensitivity within IRIDIA-AF",
               "Matched episodes with both windows. Each patient was held out once.")
        rows=[]
        for study,label in [("onset","At onset"),("at_30min","At minute 30")]:
            values=within.query("study==@study and baseline=='density_6h' and model=='density_24h'").set_index("metric")
            a,b=values.loc["auc"],values.loc["brier"]
            rows.append([label,f"{a.episodes} / {a.patients}",pair(a.base_value,a.model_value),pair(b.base_value,b.model_value)])
        table(f,["Forecast time","Episodes / people","AUROC · 6 → 24 h","Brier · 6 → 24 h"],
              rows,[.24,.24,.26,.26],box=(.06,.36,.88,.28))
        footer(f,"These models both include density. At onset the Brier change was +0.001 (95% interval −0.151 to +0.126). At minute 30 only seven episodes ended; 438 of 500 bootstrap draws were usable, so no interval is shown.")
        save(pdf,f,16)

        data=pd.read_parquet(TABLES/"landmark.parquet").query("minutes==30 and status=='defined'")
        for hours, expected in [
            (1.5,((91,100,5),(122,219,10))),
            (2,((106,84,6),(149,190,12))),
            (6,((163,21,12),(249,77,25))),
        ]:
            for exposure,want in zip(("pre_onset","recent"),expected):
                e,o,u=observed_density_groups(data,hours,exposure)
                assert (len(e),len(o),u)==want

        f=page("How to read the two density figures",
               "Start with a known-onset AF episode observed continuing beyond minute 30.")
        paragraphs(f,[
            ("Which six hours are scored?","Pre-onset uses the six hours before AF onset. Recent uses the six hours ending 30 minutes after AF onset, including the first 30 minutes of the current AF episode."),
            ("How do we assign the two curves?","A known AF ending at or before the stated cutoff goes on the solid curve. The same run must be observed beyond that time to go on the dashed curve."),
            ("What do the axes mean?","Read a density on the horizontal axis. The vertical axis is the percentage of episodes in that curve with density at or below that number."),
            ("Why do the counts differ?","No prior AF makes pre-onset density undefined. The first 30 minutes of current AF can make the later window eligible. If follow-up ends without establishing the outcome, neither curve includes that episode."),
        ])
        footer(f,"These figures describe density within observed outcome groups. The height of a curve is not the probability of an AF episode ending.")
        save(pdf,f,17)

        f=observed_density_figure(data,(1.5,))
        f.savefig(ROOT/"figures/chris_density_by_90min_outcome.pdf")
        f.savefig(ROOT/"figures/chris_density_by_90min_outcome.png",dpi=160)
        save(pdf,f,18)

        f=observed_density_figure(data,(2,6))
        f.savefig(ROOT/"figures/chris_density_by_2h_6h_outcome.pdf")
        f.savefig(ROOT/"figures/chris_density_by_2h_6h_outcome.png",dpi=160)
        save(pdf,f,19)

        f=page("What should we test next?","The strongest signal was the duration of the last completed episode, measured at onset.")
        paragraphs(f,[
            ("What we learned","Density describes clustering, with many windows near 1. Across model forms, lookbacks and eligibility rules, it contributed little consistent predictive information."),
            ("What improved","Last duration improved probability error in two cohort holdouts. IRIDIA-AF remained overpredicted. The gain was less clear after the episode had already lasted 30 minutes."),
            ("Question for Chris","Would an independent test of the frozen onset model change how we value episode-level monitoring data? Which cohort has enough annotated starts, endings, and known follow-up to run that test?"),
        ],step=.155)
        footer(f,"Backup results in the companion notes: same-window offsets, rhythm-definition sensitivity, recurrence, repeatability, and the separate daily-burden reconstruction analysis.")
        save(pdf,f,20)


if __name__ == "__main__":
    main()
