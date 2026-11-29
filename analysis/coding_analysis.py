"""Tables for the failure analysis (RQ2) from the three verified REVIEW workbooks.

Usage: python coding_analysis.py "<thesis>/05. Results/Full Runs" "<output folder>"
Reads the 'Review' sheet of each Full_Litleo_*_REVIEW.xlsx, keeps the rows with in_coding_sample == 'yes'
(100 codings per model) and writes the counts used in the Results chapter as CSV files
(code, stage, band, direction, gap size, test, AI-proposal agreement, INST flag)
plus coding_verified_300.csv (one row per coding, without image links).
Needs pandas, numpy, openpyxl.
"""
import sys, glob, os, warnings
import numpy as np, pandas as pd, openpyxl

warnings.filterwarnings('ignore')
base, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
NAMES = {'Gemma': 'Gemma 4 31B', 'Magistral': 'Magistral Small 1.2', 'Qwen': 'Qwen 3.8-27B'}
STAGE = {'VIS': '1 Perception', 'HAL': '1 Perception', 'SPT': '2 Layout',
         'CAL': '3 Math judgment', 'KNW': '3 Math judgment', 'REA': '3 Math judgment',
         'TASK': '3 Math judgment', 'CTX': '3 Math judgment',
         'RUB-EXT': '4 Rubric', 'RUB-OMIT': '4 Rubric', 'RUB-ALT': '4 Rubric',
         'RUB-PRP': '4 Rubric', 'RUB-SUM': '4 Rubric', 'OUT': '5 Output',
         'REF-KEY': 'Not model', 'REF-PMT': 'Not model', 'UNC': 'Not model'}
ORDER = ['Qwen 3.8-27B', 'Gemma 4 31B', 'Magistral Small 1.2']

rows = []
for f in sorted(glob.glob(os.path.join(base, 'Full*', '*REVIEW.xlsx'))):
    tag = os.path.basename(f).split('_')[2]
    key = [k for k in NAMES if tag.startswith(k)][0]
    ws = openpyxl.load_workbook(f, data_only=True, read_only=True)['Review']
    r = list(ws.iter_rows(values_only=True))
    h = r[0]
    for x in r[1:]:
        d = dict(zip(h, x))
        if d.get('in_coding_sample') == 'yes':
            d['model'] = NAMES[key]
            rows.append(d)
s = pd.DataFrame(rows)
assert len(s) == 300, len(s)
assert (s.verifier == 'Ibrahim').all()

s['code'] = s['verified_primary']
s['stage'] = s.code.map(STAGE)
s['gap'] = s['diff_max (model-TA)']
s['agap'] = s['abs_diff_max']
s['direction'] = np.where(s.gap > 0, 'over-grade', 'under-grade')
s['agree_proposed'] = s['proposed_primary (Claude)'] == s.code


def save(df, name):
    df.to_csv(os.path.join(out, name))
    print(name)
    print(df.to_string())
    print()


def by_model(a):
    return pd.crosstab(a, s.model).reindex(columns=ORDER, fill_value=0).assign(total=lambda x: x.sum(1))


save(by_model(s.code), 'T_coding_by_code.csv')
save(by_model(s.stage), 'T_coding_by_stage.csv')
save(pd.crosstab([s.model, s.TA_band], s.stage), 'T_coding_band_by_stage.csv')
save(pd.crosstab(s.stage, s.direction, margins=True), 'T_coding_direction_by_stage.csv')
save(pd.crosstab(s.code, s.direction, margins=True), 'T_coding_direction_by_code.csv')
save(pd.crosstab(s.model, s.direction, normalize='index').round(3), 'T_coding_direction_by_model.csv')
save(s.groupby('stage').agap.agg(['count', 'mean', 'median']).round(2), 'T_coding_gap_by_stage.csv')
save(s.groupby('code').agap.agg(['count', 'mean', 'median']).round(2), 'T_coding_gap_by_code.csv')
save(pd.crosstab(s.model, pd.cut(s.agap, [0, 1, 2, 3, 5, 10], labels=['1', '2', '3', '4-5', '6-10'])).reindex(ORDER),
     'T_coding_gap_size.csv')
save(pd.crosstab(s.test + ' ' + s.question, s.stage), 'T_coding_test_by_stage.csv')
save(s.groupby('model').agree_proposed.agg(['sum', 'mean']).round(3), 'T_coding_proposal_agreement.csv')
save(pd.crosstab(s.model, s['INST (median=TA, max≠TA)'].fillna('no')), 'T_coding_inst.csv')
s.drop(columns=['open image', 'rendered view'], errors='ignore').to_csv(os.path.join(out, 'coding_verified_300.csv'), index=False)
