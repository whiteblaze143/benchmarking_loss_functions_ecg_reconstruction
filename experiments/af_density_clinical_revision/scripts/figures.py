"""Clinical schematic and data figures using the locked sample and aggregate results."""
from analyze import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F=BASE/"figures"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold"})
BLUE="#276B91"; RED="#B65336"; GRAY="#65727A"; COLORS={"IRIDIA":"#32769B","LTAFDB":"#A15D26","SHDB":"#397F64"}

def save(fig,name):
    fig.savefig(F/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(F/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

def schematic():
    sys.path.insert(0,str(ROOT/"experiments/af_density_termination"))
    from density_fast import exact_density
    fig,axs=plt.subplots(1,2,figsize=(11,3.7),gridspec_kw={"width_ratios":[1.3,1]})
    ax=axs[0];ax.set_xlim(0,6);ax.set_ylim(0,3.1);ax.set_yticks([]);ax.set_xticks([0,1,2,3,4,5,6],["−6","−5","−4","−3","−2","−1","0"]);ax.set_xlabel("Hours before onset");ax.set_title("A. Same burden, different density")
    for y,segments,label in [(2.1,[(.5,1),(2.5,3),(4.5,5)],"Distributed AF"),(.85,[(2.5,4)],"Concentrated AF")]:
        ax.plot([0,6],[y,y],color=GRAY,lw=4)
        for a,b in segments: ax.plot([a,b],[y,y],color=RED,lw=8,solid_capstyle="butt")
        dens=exact_density(segments,6)
        ax.text(.02,y+.23,label,fontsize=10)
        ax.text(5.98,y+.23,f"Burden 25%   Density {dens:.2f}",ha="right",fontsize=10)
    ax.text(.02,.10,"Illustrative histories; red = AF",fontsize=9,color=GRAY)
    ax=axs[1];ax.set_xlim(-.25,4.35);ax.set_ylim(-.3,3.1);ax.axis("off");ax.set_title("B. Index episode and outcome")
    # Equal spacing is deliberate: this panel is a schematic rather than a scaled time axis.
    marks=[(0,"Onset"),(1.1,"6 min"),(3.1,"60 min"),(4.2,"66 min")]
    for x,label in marks:
        ax.plot([x,x],[.65,2.25],color=GRAY,lw=1,ls=":")
        ax.text(x,.46,label,ha="center",fontsize=10)
    ax.plot([0,1.1],[2.05,2.05],color=RED,lw=7,solid_capstyle="butt")
    ax.plot([1.1,4.2],[2.05,2.05],color=RED,lw=2,ls="--")
    ax.text(.55,2.35,"AF persists",ha="center",fontsize=9)
    ax.text(1.1,1.78,"Landmark",ha="center",fontsize=10,weight="bold")
    for x,y,label in [(3.1,1.22,"54 min remaining"),(4.2,.83,"60 min remaining")]:
        ax.annotate("",xy=(x,y),xytext=(1.1,y),arrowprops={"arrowstyle":"<->","color":BLUE,"lw":1.3})
        ax.text((x+1.1)/2,y+.09,label,ha="center",fontsize=9,color=BLUE)
    ax.text(2.15,.04,"Outcome: observed AF → non-AF\nTime axis schematic",ha="center",fontsize=9)
    fig.tight_layout(w_pad=3);save(fig,"FIG1_METHOD")

def clinical():
    d=load(MAN/"manifest_holter_3cohort.parquet");defined=d[d.d10.notna()].copy()
    g=pd.read_csv(OUT/"clinical_groups.csv");p=pd.read_csv(OUT/"holter_adjusted_probability.csv");curves=pd.read_csv(OUT/"burden_stratified_curves.csv")
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    for ax,h in zip(axs,[54,60]):
        z=p[(p.fit_horizon=="full")&(p.endpoint_min==h)]
        for model,color,label in [("M3",BLUE,"Burden adjusted"),("M5",RED,"Burden + history adjusted")]:
            t=z[z.model==model].sort_values("density")
            ax.plot(t.density,t.probability,color=color,marker="o",label=label)
            ax.fill_between(t.density,t.lo,t.hi,color=color,alpha=.17)
        ax.set(xlabel="Historical AF density (0–1)",ylim=(0,1),title=f"Termination by {h+6} min from onset")
        ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Estimated termination probability")
    axs[1].legend(frameon=False,fontsize=9,loc="lower left")
    fig.suptitle("AF density and subsequent termination at comparable burden")
    fig.text(.5,.015,"452 episodes / 106 patients · model-standardized estimates · 95% patient-bootstrap intervals",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95))
    save(fig,"FIG2_ADJUSTED_PROBABILITY")
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for c,t in defined.groupby("cohort"):
        axs[0,0].scatter(t.w6h_burden*100,t.w6h_density,s=12,alpha=.5,color=COLORS[c],label=f"{c} ({len(t)} / {t.patient_id.nunique()})",rasterized=True)
    axs[0,0].set(xlabel="Historical AF burden (%)",ylabel="Historical AF density",title="A. Burden versus density");axs[0,0].legend(frameon=False,fontsize=8)
    groups=pd.cut(defined.w6h_burden,[0,.25,.5,.75,1],include_lowest=True)
    boxes=[grp.w6h_density.to_numpy() for _,grp in defined.groupby(groups,observed=True)]
    labs=[f"{label}\n{len(grp)}/{grp.patient_id.nunique()}" for label,grp in defined.groupby(groups,observed=True)]
    axs[0,1].boxplot(boxes,tick_labels=labs,showfliers=False);axs[0,1].set(ylabel="Density",xlabel="Burden fraction (episodes/patients)",title="B. Density within burden ranges")
    for ax,feature,title in [(axs[1,0],"burden_group","C. Termination across burden"),(axs[1,1],"density_group","D. Termination across density")]:
        x=g[(g.cohort=="all")&(g.feature==feature)];xx=np.arange(len(x));ax.errorbar(xx,x.prob,yerr=[x.prob-x.lo,x.hi-x.prob],fmt="o",color=BLUE,capsize=3)
        ax.set_xticks(xx,[f"{v.group}\n{v.episodes}/{v.patients}" for v in x.itertuples()]);ax.set(ylim=(0,1),ylabel="Probability by 66 min from onset",title=title);ax.set_xlabel("Range (episodes/patients)")
    fig.suptitle("Observed Holter histories and censoring-aware termination probabilities");fig.tight_layout();save(fig,"SUPP1_BURDEN_DENSITY")
    fig,axs=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,(b,x) in zip(axs.ravel(),curves.groupby("burden_group",sort=False)):
        for name,t in x.groupby("density_group"):
            t=t.sort_values("minute");color=RED if name.startswith("Higher") else BLUE
            ax.step(t.minute,t.prob,where="post",label=f"{name} ({t.episodes.iloc[0]}/{t.patients.iloc[0]})",color=color)
            ax.fill_between(t.minute,t.lo,t.hi,step="post",color=color,alpha=.13)
        ax.set_title(f"Historical burden {b}%");ax.legend(frameon=False,fontsize=8);ax.set_ylim(0,1)
    fig.supxlabel("Minutes since 6-minute landmark");fig.supylabel("Probability of observed AF termination");fig.suptitle("Lower versus higher density within the same burden range (episodes/patients)");fig.tight_layout();save(fig,"SUPP2_BURDEN_MATCHED_CURVES")
    # Burden time-to-termination curves across all episodes.
    d["group"]=pd.cut(d.w6h_burden,[-1e-10,0,.25,.5,.75,1.000001],labels=["0","0–25","25–50","50–75","75–100"])
    fig,ax=plt.subplots(figsize=(7,4.5));times=np.arange(0,3601,300);rng=np.random.default_rng(20261219)
    for label,t in d.groupby("group",observed=True):
        t=t.reset_index(drop=True);p=km_curve(t,times)
        bs=np.array([km_curve(t.iloc[boot_indices(t,rng)],times) for _ in range(300)])
        line=ax.step(times/60,p,where="post",label=f"{label}% ({len(t)}/{t.patient_id.nunique()})")[0];ax.fill_between(times/60,*np.quantile(bs,[.025,.975],axis=0),step="post",color=line.get_color(),alpha=.10)
    ax.set(xlabel="Minutes after landmark",ylabel="Probability of AF termination",ylim=(0,1),title="AF burden and subsequent termination, all eligible Holter episodes")
    ax.legend(frameon=False,fontsize=8,title="Burden (episodes/patients)");save(fig,"SUPP3_BURDEN_TIME_TO_EVENT")

def forest():
    x=pd.read_csv(OUT/"holter_cox.csv");x=x[(x.horizon_min=="full")&(x.feature=="d10")&x.model.isin(["M2","M3","M5"])]
    h=pd.read_csv(OUT/"holter_heterogeneity.csv");h=h[(h.subset=="IRIDIA+LTAFDB+SHDB")&((h.model=="within_between_both")&h.feature.isin(["d10_within","d10_mean"]))]
    rows=[(dict(M2="Density alone",M3="Burden-adjusted density",M5="Conventional history-adjusted density")[r.model],r.hr,r.lo,r.hi,r.episodes,r.patients) for r in x.itertuples()]
    rows += [(("Within patient" if r.feature=="d10_within" else "Between patients"),r.hr,r.lo,r.hi,r.episodes,r.patients) for r in h.itertuples()]
    fig,ax=plt.subplots(figsize=(8,4));y=np.arange(len(rows))[::-1]
    for j,(label,v,l,u,n,pt) in enumerate(rows):
        ax.errorbar(v,y[j],xerr=[[v-l],[u-v]],fmt="o",color=BLUE if j<3 else RED,capsize=3)
    ax.axvline(1,color=GRAY,ls="--");ax.set_yticks(y,[f"{r[0]} ({r[4]}/{r[5]})" for r in rows]);ax.set_xlabel("Termination hazard ratio per 0.10 higher density (95% CI)");ax.set_title("Progressive adjustment and patient-level variation");save(fig,"FIG3_PROGRESSIVE_ADJUSTMENT")

def zenodo():
    w=pd.read_csv(OUT/"zenodo_window_eligibility.csv");a=pd.read_csv(OUT/"zenodo_window_associations.csv");z=pd.read_csv(OUT/"zenodo_cox.csv");h=pd.read_csv(OUT/"holter_cox.csv")
    fig,axs=plt.subplots(2,2,figsize=(11,8));axs=axs.ravel()
    for data,label,color,y in [(h,"Holter",BLUE,0),(z,"Zenodo",RED,1)]:
        for j,model in enumerate(["M3","M5"]):
            q=data[(data.horizon_min=="full")&(data.model==model)&(data.feature=="d10")].iloc[0]
            axs[0].errorbar(q.hr,2*j+y,xerr=[[q.hr-q.lo],[q.hi-q.hr]],fmt="o",color=color,capsize=2)
    axs[0].axvline(1,color=GRAY,ls="--");axs[0].set_yticks([0,1,2,3],["Burden: Holter (452/106)","Burden: Zenodo (101/11)","History: Holter (452/106)","History: Zenodo (101/11)"]);axs[0].set_title("A. Burden and history-adjusted HR");axs[0].set_xlabel("HR per 0.10 (95% CI)")
    for cov,colour in [("strict100",BLUE),("coverage95",RED)]:
        q=w[(w.coverage==cov)&(w.population=="natural")];axs[1].plot(q.W_hours,q.defined,"o-",color=colour,label={"strict100":"100% observed rhythm","coverage95":"≥95% observed rhythm"}[cov])
        for r in q.itertuples():axs[1].annotate(str(r.defined_patients),(r.W_hours,r.defined),fontsize=7,xytext=(0,5),textcoords="offset points")
        t=a[(a.coverage==cov)&(a.population=="natural")&(a.model=="M3")&(a.status=="fit")];axs[2].errorbar(t.W_hours,t.hr,yerr=[t.hr-t.lo,t.hi-t.hr],fmt="o-",color=colour,capsize=2,label={"strict100":"100% observed rhythm","coverage95":"≥95% observed rhythm"}[cov])
    axs[1].set(title="B. Density-defined eligibility",xlabel="History (hours)",ylabel="Episodes (labels: patients)");axs[1].legend(frameon=False,fontsize=8)
    axs[2].axhline(1,color=GRAY,ls="--");axs[2].set(title="C. Zenodo burden-adjusted HR",xlabel="History (hours)",ylabel="HR per 0.10 (95% CI)")
    q=pd.read_csv(OUT/"zenodo_window_prediction.csv")
    q=q[(q.coverage=="coverage95")&(q.population=="matched_alt")&(q.status=="fit")]
    for model,part in q.groupby("model"):
        part=part.sort_values("W_hours")
        axs[3].errorbar(part.W_hours,part.delta_auc,yerr=[np.maximum(0,part.delta_auc-part.auc_lo),np.maximum(0,part.auc_hi-part.delta_auc)],fmt="o-",capsize=2,label=model.split("_")[0])
        if model.startswith("M03"):
            for r in part.itertuples():axs[3].annotate(str(r.patients),(r.W_hours,r.delta_auc),xytext=(0,5),textcoords="offset points",fontsize=7)
    axs[3].axhline(0,color=GRAY,ls="--");axs[3].set(title="D. AUROC gain from adding density",xlabel="History (hours)",ylabel="AUROC change (95% interval)");axs[3].legend(frameon=False,fontsize=8,title="≥95% coverage; labels: patients")
    for ax in axs[1:]:
        ax.set_xscale("log")
        ax.set_xticks([1,3,6,12,24,48,72],["1","3","6","12","24","48","72"])
    fig.suptitle("Independent cohort and extended observation sensitivity");fig.tight_layout(w_pad=2);save(fig,"FIG4_ZENODO_ASSESSMENT")

if __name__=="__main__":
    schematic()
    if sys.argv[1]=="primary":clinical();forest()
    elif sys.argv[1]=="zenodo":zenodo()
