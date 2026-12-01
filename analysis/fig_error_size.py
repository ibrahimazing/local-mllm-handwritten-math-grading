"""Data behind the error-size figure (Results 4.2): share of answers per system that equal the human-verified
grade or differ from it by 1-2, 3-5 or more than 5 points (provisional grade = maximum of five runs).

Usage: python fig_error_size.py "<Analysis (RQ1-RQ3) folder>"
Input: items_all_systems.csv (1,625 answers per system). Output: F_error_size.csv
"""
import sys, os
import numpy as np, pandas as pd

A = sys.argv[1]
d = pd.read_csv(os.path.join(A, 'items_all_systems.csv'))
d['gap'] = (d.g_max - d.score_TA).abs()
d['size'] = pd.cut(d.gap, [-0.1, 0, 2, 5, 10], labels=['Exact', '1-2 points', '3-5 points', 'More than 5 points'])
out = pd.crosstab(d.system, d['size'])
out['n'] = out.sum(axis=1)
for c in ['Exact', '1-2 points', '3-5 points', 'More than 5 points']:
    out[c + ' (%)'] = (100 * out[c] / out.n).round(1)
out = out.reindex(['GPT-5.1', 'Qwen 3.8-27B', 'Gemma 4 31B', 'Magistral Small 1.2'])
out.to_csv(os.path.join(A, 'F_error_size.csv'))
print(out.to_string())
