"""Paired comparison of the local models (RQ1): bootstrap on QWK and exact agreement, McNemar-type sign test.
Usage: python pairwise_local_models.py <path to items_all_systems.csv>
Reads the per-answer table written by rq1_full_analysis.py (provisional grade = maximum of five runs).
Seed 2026, 2,000 resamples of answers (same as the primary analysis).
"""
import sys
from math import comb
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1])
P = {k: g.set_index('identifier') for k, g in d.groupby('system')}
ids = P['Gemma 4 31B'].index
TA = P['Gemma 4 31B'].loc[ids, 'score_TA'].values
g = {k: P[k].loc[ids, 'g_max'].values for k in ['Gemma 4 31B', 'Qwen 3.8-27B', 'Magistral Small 1.2']}
typo = P['Gemma 4 31B'].loc[ids, 'key_typo'].values.astype(bool)

def qwk(a, b, K=11):
    a = a.astype(int); b = b.astype(int)
    O = np.zeros((K, K)); np.add.at(O, (a, b), 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = ((np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2) / (K - 1) ** 2
    return 1 - (W * O).sum() / (W * E).sum()

def sign_test(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)

def paired(a, b, label):
    rng = np.random.default_rng(2026); n = len(TA); dq = []; de = []
    for _ in range(2000):
        ix = rng.integers(0, n, n)
        dq.append(qwk(TA[ix], g[a][ix]) - qwk(TA[ix], g[b][ix]))
        de.append(np.mean(g[a][ix] == TA[ix]) - np.mean(g[b][ix] == TA[ix]))
    wa = int(((g[a] == TA) & (g[b] != TA)).sum()); wb = int(((g[a] != TA) & (g[b] == TA)).sum())
    q = np.percentile(dq, [2.5, 97.5]); e = np.percentile(de, [2.5, 97.5])
    print(f"{label}: dQWK {qwk(TA, g[a]) - qwk(TA, g[b]):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]; "
          f"dExact {np.mean(g[a] == TA) - np.mean(g[b] == TA):+.3f} [{e[0]:+.3f}, {e[1]:+.3f}]; "
          f"discordant {wa}/{wb}, sign test p = {sign_test(wa, wb):.2g}")

paired('Gemma 4 31B', 'Qwen 3.8-27B', 'Gemma - Qwen')
paired('Gemma 4 31B', 'Magistral Small 1.2', 'Gemma - Magistral')
paired('Qwen 3.8-27B', 'Magistral Small 1.2', 'Qwen - Magistral')
G, Q, M = (g[k] for k in ['Gemma 4 31B', 'Qwen 3.8-27B', 'Magistral Small 1.2'])
print('Excluding the 31 key-typo answers (descriptive):')
for k in g:
    print(f"  {k}: exact {np.mean(g[k][~typo] == TA[~typo]):.3f}, QWK {qwk(TA[~typo], g[k][~typo]):.3f}")
print('Answers where at least one local model equals the human-verified grade:', round(float(((G == TA) | (Q == TA) | (M == TA)).mean()), 3))
print('Answers wrong for all three:', int(((G != TA) & (Q != TA) & (M != TA)).sum()), '| excluding key-typo answers:', int(((G != TA) & (Q != TA) & (M != TA) & ~typo).sum()))
