"""Plot synthetic QRS-locked residual ratios for template methods."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    d = pd.read_csv(ROOT/'results/atrial_frequency_simulation.csv')
    d = d[d.fs == 500].set_index(['scenario', 'method'])
    cases = [('clean', 'Clean'), ('low_atrial_amplitude', 'Low atrial amplitude'),
             ('frequency_modulation', 'Frequency modulation'), ('variable_ventricular', 'Variable ventricular'),
             ('ectopy_and_alignment_error', 'Ectopy / alignment error'), ('wander_motion_noise', 'Wander / motion / noise'),
             ('clipped', 'Clipping'), ('absent_regular_slow', 'Absent atrial, slow regular'),
             ('absent_regular_fast', 'Absent atrial, fast regular'), ('absent_irregular', 'Absent atrial, irregular')]
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout='constrained')
    for i, (scenario, _) in enumerate(cases):
        for method, offset, color, marker in [('median_template', .12, '#225c80', 'o'),
                                               ('adaptive_template', -.12, '#b87440', 's')]:
            row = d.loc[(scenario, method)]
            ax.plot(row.median_qrs_residual_ratio, len(cases)-1-i+offset, marker, color=color, markersize=4)
    ax.set_yticks(range(len(cases)-1, -1, -1), [c[1] for c in cases])
    ax.set_xlabel('Median QRS-locked residual / original RMS')
    ax.plot([], [], 'o', color='#225c80', label='Median template')
    ax.plot([], [], 's', color='#b87440', label='Adaptive template')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.savefig(ROOT/'figures/qrst_synthetic_validation.pdf')
    fig.savefig(ROOT/'figures/qrst_synthetic_validation.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
