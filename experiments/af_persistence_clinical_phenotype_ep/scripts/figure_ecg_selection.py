"""Display early ECG selection and observed outcome composition."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    support = pd.read_csv(ROOT/'results/early_ecg_selection.csv').set_index(['cohort', 'candidate_status'])
    contrast = pd.read_csv(ROOT/'results/ecg_selection_outcome_contrast.csv').set_index('cohort')
    cohorts = ['IRIDIA', 'LTAFDB', 'SHDB', 'ZENODO']
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True, layout='constrained')
    axes[1].axvline(0, color='.6', linestyle='--', linewidth=.8)
    for i, cohort in enumerate(cohorts):
        y = 3-i
        passed = support.loc[(cohort, 'passes')]
        row = contrast.loc[cohort]
        axes[0].barh(y, 100*passed.episodes/row.episodes, color='#225c80', height=.5)
        axes[0].text(100*passed.episodes/row.episodes + 1, y,
                     f'{int(passed.episodes)}/{int(row.episodes)}', va='center', fontsize=8)
        axes[1].plot([row.lower, row.upper], [y, y], color='#225c80')
        axes[1].plot(row.difference, y, 'o', color='#225c80', markersize=4)
        axes[1].text(.43, y, str(int(row.patients)), va='center', fontsize=8)
    axes[0].set_yticks([3, 2, 1, 0], ['IRIDIA', 'LTAFDB', 'SHDB', 'Zenodo'])
    axes[0].set_xlim(0, 75)
    axes[0].set_xlabel('First-minute windows passing (%)')
    axes[1].set_xlim(-.7, .55)
    axes[1].set_xlabel('Termination fraction: pass − fail')
    axes[1].text(.43, 3.55, 'Patients', fontsize=8)
    fig.savefig(ROOT/'figures/ecg_selection_support.pdf')
    fig.savefig(ROOT/'figures/ecg_selection_support.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
