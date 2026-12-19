"""Plot exploratory early-to-late candidate electrical-rate changes."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    data = pd.read_csv(ROOT/'results/early_ecg_trajectory_cohort.csv')
    data = data[data.metric == 'early_late_afr_change'].set_index('cohort')
    cohorts = ['IRIDIA', 'LTAFDB', 'SHDB', 'ZENODO']
    fig, ax = plt.subplots(figsize=(7.1, 2.8), layout='constrained')
    ax.axvline(0, color='.6', linestyle='--', linewidth=.8)
    for i, cohort in enumerate(cohorts):
        row = data.loc[cohort]
        y = 3-i
        ax.plot([row.lower, row.upper], [y, y], color='#225c80')
        ax.plot(row['median'], y, 'o', color='#225c80', markersize=4)
        ax.text(48, y, f'{int(row.episodes)}/{int(row.patients)}', va='center', fontsize=8)
    ax.set_yticks([3, 2, 1, 0], ['IRIDIA', 'LTAFDB', 'SHDB', 'Zenodo'])
    ax.set_xlim(-12, 60)
    ax.set_xlabel('Candidate rate change: late − early (cycles/min)')
    ax.text(48, 3.5, 'Episodes / patients', fontsize=8)
    fig.savefig(ROOT/'figures/ecg_candidate_trajectory.pdf')
    fig.savefig(ROOT/'figures/ecg_candidate_trajectory.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
