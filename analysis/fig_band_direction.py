"""Data behind Figures 2-4: disagreements per local model by human-verified grade band (0-2, 3-8, 9-10)
and direction (over-/under-graded), with the most frequent verified failure code among the coded answers.

Usage: python fig_band_direction.py "<Analysis (RQ1-RQ3) folder>"
Inputs: items_all_systems.csv, coding_analysis/coding_verified_300.csv
Output: coding_analysis/F_band_direction.csv (one row per model x band x direction).
Key-typo answers are excluded, so counts sum to Table 8. The figures in the manuscript are native
Word charts built from this table (each chart's data can be edited in Word via Edit Data).
"""
import sys, os
import numpy as np, pandas as pd

A = sys.argv[1]
BANDS = ['Low (0-2)', 'Middle (3-8)', 'High (9-10)']
d = pd.read_csv(os.path.join(A, 'items_all_systems.csv'))
d = d[(d.system != 'GPT-5.1') & (~d.key_typo.astype(bool)) & (d.g_max != d.score_TA)].copy()
d['band'] = pd.cut(d.score_TA, [-1, 2, 8, 10], labels=BANDS)
d['direction'] = np.where(d.g_max > d.score_TA, 'Over-graded', 'Under-graded')
counts = d.groupby(['system', 'band', 'direction'], observed=False).size().rename('disagreements').reset_index()

s = pd.read_csv(os.path.join(A, 'coding_analysis', 'coding_verified_300.csv'))
s['band'] = s.TA_band.map({'low 0-2': BANDS[0], 'middle 3-8': BANDS[1], 'high 9-10': BANDS[2]})
s['direction'] = np.where(s.gap > 0, 'Over-graded', 'Under-graded')
rows = []
for (m, b, di), x in s.groupby(['model', 'band', 'direction']):
    vc = x.code.value_counts()
    rows.append(dict(system=m, band=b, direction=di, n_coded=len(x),
                     modal_code='/'.join(sorted(vc[vc == vc.max()].index)), n_modal=int(vc.max())))
out = counts.merge(pd.DataFrame(rows), on=['system', 'band', 'direction'], how='left')
out.to_csv(os.path.join(A, 'coding_analysis', 'F_band_direction.csv'), index=False)
print(out.to_string())
