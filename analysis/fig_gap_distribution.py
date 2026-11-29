"""Figure: signed gap (model - human-verified grade) of every disagreement, per local model,
with the most frequent verified failure code among the coded answers at each gap.

Usage: python fig_gap_distribution.py "<Analysis (RQ1-RQ3) folder>" "<output.png>"
Inputs: F_gap_size_distribution.csv (all disagreements, key-typo answers excluded)
        coding_analysis/coding_verified_300.csv (written by coding_analysis.py)
Writes the PNG (300 dpi) and F_gap_modal_code.csv next to the coding tables.
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A, out = sys.argv[1], sys.argv[2]
dist = pd.read_csv(os.path.join(A, 'F_gap_size_distribution.csv')).set_index('system')
dist.columns = [int(float(c)) for c in dist.columns]
s = pd.read_csv(os.path.join(A, 'coding_analysis', 'coding_verified_300.csv'))

rows = []
for (m, g), x in s.groupby(['model', 'gap']):
    vc = x.code.value_counts()
    top = sorted(vc[vc == vc.max()].index)
    rows.append(dict(model=m, gap=int(g), n_coded=len(x), modal_code='/'.join(top), n_modal=int(vc.max())))
modal = pd.DataFrame(rows)
modal.to_csv(os.path.join(A, 'coding_analysis', 'F_gap_modal_code.csv'), index=False)

ORDER = ['Qwen 3.8-27B', 'Gemma 4 31B', 'Magistral Small 1.2']
UNDER, OVER = '#257de0', '#ec4647'   # diverging pair of the reference palette (validated)
INK, GRID = '#333333', '#d9d9d9'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 10})
gaps = [g for g in range(-10, 11) if g != 0]
fig, axes = plt.subplots(3, 1, figsize=(6.5, 7.6), sharex=True)
for ax, m in zip(axes, ORDER):
    counts = [int(dist.loc[m].get(g, 0)) for g in gaps]
    ax.bar(gaps, counts, width=0.78, color=[UNDER if g < 0 else OVER for g in gaps], zorder=2)
    top = max(counts)
    mm = modal[modal.model == m].set_index('gap')
    for g, c in zip(gaps, counts):
        if g in mm.index:
            r = mm.loc[g]
            lab = r.modal_code.replace('/', ' = ')
            ax.text(g, c + top * 0.03, f"{lab}  {r.n_modal}/{r.n_coded}", ha='center', va='bottom',
                    rotation=90, fontsize=7, color=INK)
    ax.set_ylim(0, top * 1.75)
    ax.set_title(f"{m} (n = {sum(counts):,} disagreements)", loc='left', fontsize=10, color=INK)
    ax.set_ylabel('Answers', color=INK)
    ax.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.axvline(0, color='#999999', linewidth=0.8)
axes[-1].set_xticks(gaps)
axes[-1].set_xlabel('Signed gap: provisional grade minus human-verified grade (points)', color=INK)
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color=UNDER, label='Under-graded (model lower)'),
                        Patch(color=OVER, label='Over-graded (model higher)')],
               loc='upper right', frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=300)
print(modal.to_string())
