"""Add analysis context to a separate copy of the blinded ECG packet."""
from io import BytesIO
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from pypdf import PdfReader, PdfWriter

from run_all import FROZEN

root=Path(__file__).resolve().parent
review=root/"clinical_review"
if "--supplement" in sys.argv:
    review=review/"supplement"
destination=review
destination.mkdir(exist_ok=True,parents=True)
key=pd.read_csv(review/"case_key.csv",dtype={"record":str})
rhythm=pd.read_parquet(FROZEN/"stage1/rhythm_intervals.parquet")
episodes=pd.read_parquet(FROZEN/"stage2/runs_g0.parquet").set_index("run_id")
blinded=PdfReader(review/"blinded_transition_strips.pdf")
assert len(blinded.pages)==len(key)
assert key.case.tolist()==list(range(1,len(key)+1))
context=BytesIO()
palette={"AF":"#164767","unknown":"#a88664","nonAF":"#c6d1da"}
with PdfPages(context) as pdf:
    for row in key.itertuples():
        ep=episodes.loc[row.run]
        source=rhythm[(rhythm.record==row.record)&(rhythm.cohort==row.cohort)].sort_values("start_sec")
        assert not source.empty
        start=row.history_start
        end=row.offset
        fig,ax=plt.subplots(figsize=(10,4.5))
        fig.subplots_adjust(left=.09,right=.95,top=.66,bottom=.41)
        for r in source.itertuples():
            a,b=max(r.start_sec,start),min(r.end_sec,end)
            if a<b:
                ax.broken_barh([( (a-start)/3600, (b-a)/3600 )],(.3,.4),
                               color=palette.get(r.rhythm,palette["nonAF"]),linewidth=0)
        ax.axvline((ep.onset_sec-start)/3600,color="#943a21",ls="--",label="Index onset")
        observed=getattr(row,"terminated",True)
        ax.axvline((end-start)/3600,color="#263746",ls=":",
                   label="Annotated offset" if observed else "Observation boundary")
        ax.set(xlabel="Hours from start of pre-onset history",yticks=[],
               xlim=(0,(end-start)/3600+.03),ylim=(0,1))
        ax.spines[["left","top","right"]].set_visible(False)
        ax.legend(loc="upper center",frameon=False,ncol=2,fontsize=8)
        fig.text(.09,.91,f"Case {row.case:02d}  |  Rhythm history",fontsize=17,weight="bold")
        fig.text(.09,.82,f"{row.cohort}  •  Pre-onset burden {row.prior_burden:.1%}  •  "
                 f"Density {row.prior_density:.3f}  •  {row.prior_runs} AF runs",fontsize=11)
        fig.text(.09,.75,f"Longest preceding run {row.longest_sec/60:.1f} min  •  "
                 f"Index duration {row.episode_duration/60:.1f} min",fontsize=10)
        fig.text(.09,.26,"Source timeline: AF in blue, other labeled rhythm in gray, unknown in brown.",
                 fontsize=9)
        endpoint="Observed annotated offset" if observed else "Censored at observation boundary"
        fig.text(.09,.19,f"{endpoint}. Following annotation: {row.annotation_after}.",
                 fontsize=9)
        fig.text(.09,.12,"Waveform review is required to adjudicate the actual transition.",fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
context.seek(0)
context_pages=PdfReader(context)
writer=PdfWriter()
for i in range(len(key)):
    writer.add_page(context_pages.pages[i])
    writer.add_page(blinded.pages[i])
file=destination/"context_and_transition_strips.pdf"
with file.open("wb") as f:
    writer.write(f)
assert len(PdfReader(file).pages)==2*len(key)
