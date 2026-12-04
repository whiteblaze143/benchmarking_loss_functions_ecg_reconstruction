"""Render the six-hour AF comparison for author review."""
import csv
from pathlib import Path
from math import isclose

import matplotlib.pyplot as plt
from PIL import Image

root = Path(__file__).resolve().parents[1]
source = root / "source_data"
run = root.parents[1] / "results/run_20261128T042010Z_cc84d8b0/aim2"
out = root / "hrs/HRS_2027_Clinical_Review"
with (source / "HRS_Principal_PanelA_intervals.csv").open() as f:
    intervals = list(csv.DictReader(f))
with (source / "HRS_Principal_PanelA_cases_summary.csv").open() as f:
    cases = list(csv.DictReader(f))
with (run / "threshold_disagreement.csv").open() as f:
    row, = [r for r in csv.DictReader(f) if
            (r['rhythm_tier'], r['coverage_filter'], r['stratum'], r['threshold_sec'])
            == ('harmonized_annotation', 'all', 'POOLED', '21600')]
total = int(row['n_windows_daily_ge_T'])
short = int(row['n_windows_disagree'])
long = int(row['n_windows_both_ge_T'])
assert short + long == total

plt.rcParams.update({'font.family': 'Clear Sans', 'font.size': 10,
                     'text.color': '#182d3a', 'pdf.fonttype': 42})
fig = plt.figure(figsize=(7.6, 4.8))
fig.text(.05,.93,'Six hours of atrial fibrillation on Holter monitoring',family='STIXGeneral',size=19,weight='bold')
fig.text(.05,.83,'A   Two 24-hour recordings',size=12,weight='bold')
colors = {'AF':'#145b69','nonAF':'#dee5e8','unknown':'#858e92'}
ax = fig.add_axes([.05,.53,.61,.22], xlim=(0,24), ylim=(-.5,1.5))
for i, case in enumerate(cases):
    segments = [s for s in intervals if s['case_label'] == case['case_label']]
    durations = []
    for s in segments:
        start, end = float(s['start_hour']), float(s['end_hour'])
        ax.broken_barh([(start,end-start)], (1-i-.16,.32),
                       facecolors=colors[s['rhythm']], linewidths=0)
        if s['rhythm'] == 'AF':
            durations.append(end-start)
    assert isclose(sum(durations),float(case['cumulative_af_hours']))
    assert isclose(max(durations),float(case['longest_run_hours']))
    assert len(durations) == int(case['n_harmonized_runs'])
    y = .53 + .22 * (1.5-i)/2
    fig.text(.69,y+.008,f'{sum(durations):.1f} h total AF',size=11,weight='bold')
    fig.text(.69,y-.034,f'{len(durations)} episodes, longest {max(durations):.1f} h'
             if len(durations)>1 else 'One continuous episode',size=9)
ax.set(yticks=[],xticks=[0,6,12,18,24],xlabel='Hours from recording start')
ax.spines[:].set_visible(False)
ax.tick_params(length=2, color='#89969a')
fig.text(.05,.39,'Dark teal indicates atrial fibrillation (AF). Gray indicates other or unknown rhythm.',size=9)
fig.add_artist(plt.Line2D([.05,.95],[.345,.345],transform=fig.transFigure,color='#c3ced1',lw=.7))
fig.text(.05,.28,f'B   Longest episode in {total} windows with at least 6 hours of AF',size=12,weight='bold')
ax = fig.add_axes([.05,.185,.9,.055], xlim=(0,total),ylim=(0,1))
ax.barh(.5,short,height=1,color='#145b69')
ax.barh(.5,long,left=short,height=1,color='#dee5e8')
ax.set_axis_off()
fig.text(.05,.13,f'Under 6 hours',weight='bold')
fig.text(.05,.078,f'{short} windows ({100*short/total:.1f}%)')
fig.text(.49,.13,'At least 6 hours',weight='bold')
fig.text(.49,.078,f'{long} windows ({100*long/total:.1f}%)')
fig.savefig(out.with_suffix('.pdf'))
png = out.with_suffix('.png')
fig.savefig(png,dpi=300)
with Image.open(png) as im:
    rgb = im.convert('RGB')
rgb.save(png,dpi=(300,300))
