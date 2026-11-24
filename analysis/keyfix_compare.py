"""Key-typo sensitivity analysis (Bonus 2, Q2, group 4, version B; 31 English answers).
Compares the full run (key as received) with the re-run (corrected question text) for each model.
Usage: python keyfix_compare.py "<thesis folder>"   (needs pandas, numpy, scipy, scikit-learn, openpyxl)
Writes keyfix_per_answer.csv next to this script's working directory.
"""
import sys
R = sys.argv[1].rstrip('/') + '/'
import pandas as pd, numpy as np, json
from scipy import stats
from sklearn.metrics import cohen_kappa_score
M={'Qwen 3.8-27B':'Qwen 3.8-27B','Gemma 4 31B':'Gemma 4 31B','Magistral Small 1.2':'Magistral Small 1.2'}
g=pd.read_excel(R+"03. Data/Bonus 1-3/Grades Bonus 1-3.xlsx",sheet_name='Bonus 2')[['identifier','score_TA']]
gpt=pd.read_excel(R+"03. Data/Bonus 1-3/Bonus 1-3 ENG (GPT max included).xlsx",sheet_name='Bonus 2').rename(columns={'Bonus ':'identifier'})[['identifier','score']].rename(columns={'score':'gpt'})
def load(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])
def summ(d):
    d=d.copy(); d['s']=pd.to_numeric(d['score'],errors='coerce')
    a=d.groupby('identifier').agg(mx=('s','max'),med=('s','median'),n_ok=('s','count'),sd=('s','std'))
    return a
res={}; rows=[]
for m in M:
    full=load(R+f"05. Results/Full - Litleo ({m})/SECOND_BONUS_TEST_ENG.jsonl")
    kf=load(R+f"05. Results/Key-fix re-run - Litleo ({m})/SECOND_BONUS_TEST_ENG.jsonl")
    ids=set(kf.identifier); assert len(ids)==31 and len(kf)==155
    f31=full[full.identifier.isin(ids)]; assert len(f31)==155,len(f31)
    res[m]=(full,kf,f31)
    A=summ(f31).add_suffix('_old'); B=summ(kf).add_suffix('_new')
    T=A.join(B).join(g.set_index('identifier')).join(gpt.set_index('identifier'))
    T['model']=m; rows.append(T.reset_index())
T=pd.concat(rows); T.to_csv('keyfix_per_answer.csv',index=False)
pd.set_option('display.width',250)
for m in M:
    t=T[T.model==m]; full,kf,f31=res[m]
    print('\n=====',m)
    print('parse_ok old/new:',f31.parse_ok.mean().round(3),kf.parse_ok.mean().round(3),'| finish_reason old',f31.finish_reason.value_counts().to_dict(),'new',kf.finish_reason.value_counts().to_dict())
    print('mean completion tokens old/new',f31.completion_tokens.mean().round(0),kf.completion_tokens.mean().round(0),'| mean latency',f31.latency_s.mean().round(1),kf.latency_s.mean().round(1))
    # run level
    k=f31.merge(kf,on=['identifier','iteration'],suffixes=('_o','_n'))
    k['so']=pd.to_numeric(k.score_o,errors='coerce'); k['sn']=pd.to_numeric(k.score_n,errors='coerce')
    ok=k.dropna(subset=['so','sn']); d=ok.sn-ok.so
    print('run-level pairs',len(ok),'identical',(d==0).mean().round(3),'mean diff',d.mean().round(2),'mean|diff|',d.abs().mean().round(2),'| run-to-run sd old/new (within answer):',t.sd_old.mean().round(2),t.sd_new.mean().round(2))
    for c in ['mx','med']:
        o=t[c+'_old'];n=t[c+'_new'];ta=t.score_TA
        dd=n-o
        try: w=stats.wilcoxon(n,o,zero_method='wilcox').pvalue
        except Exception as e: w=np.nan
        print(f'[{c}] unchanged {int((dd==0).sum())}/31, up {(dd>0).sum()}, down {(dd<0).sum()}, mean change {dd.mean():.2f}, Wilcoxon p={w:.3f}')
        for nm,x in (('old',o),('new',n)):
            ex=(x==ta).mean(); w1=((x-ta).abs()<=1).mean(); mae=(x-ta).abs().mean(); bias=(x-ta).mean()
            try: q=cohen_kappa_score(x.round().astype(int),ta.astype(int),weights='quadratic')
            except: q=np.nan
            print(f'   vs TA {nm}: exact {ex:.3f} within1 {w1:.3f} MAE {mae:.2f} bias {bias:+.2f} QWK {q:.3f}')
        # exact agreement change discordant pairs
        b=((o==ta)&(n!=ta)).sum(); cc=((o!=ta)&(n==ta)).sum()
        from scipy.stats import binomtest
        p= binomtest(min(b,cc),b+cc,0.5).pvalue if b+cc>0 else 1
        print(f'   exact-agreement discordant: lost {b}, gained {cc}, exact McNemar p={p:.3f}')
    print('TA mean',t.score_TA.mean().round(2),'GPT mean',t.gpt.mean().round(2),'| GPT exact vs TA',(t.gpt==t.score_TA).mean().round(3))

print('\n\n######## noise baseline and whole-test effect ########')
import re
rng=np.random.default_rng(1)
out=[]
for m in M:
    full=load(R+f"05. Results/Full - Litleo ({m})/SECOND_BONUS_TEST_ENG.jsonl")
    kf=load(R+f"05. Results/Key-fix re-run - Litleo ({m})/SECOND_BONUS_TEST_ENG.jsonl")
    ids=sorted(set(kf.identifier)); f31=full[full.identifier.isin(ids)].copy()
    for d in (f31,kf): d['s']=pd.to_numeric(d.score,errors='coerce')
    # --- what did the model see / say about the typo?
    def mention(d): 
        txt=(d.reasoning.fillna('')+' '+d.output.fillna(''))
        return txt.str.contains(r'typo|missing backslash|malformed|\\cos\\left\(frac|cos\(frac|frac\{2|\bfrac\b without|LaTeX error|not rendered|garbled',case=False,regex=True)
    print('\n==',m,'| runs mentioning typo/frac issue old',int(mention(f31).sum()),'new',int(mention(kf).sum()))
    # --- noise baseline: resample 5 runs (with replacement) from each answer's OLD runs, compare maxima to old max
    old=f31.groupby('identifier').s.apply(lambda x:x.dropna().values)
    new=kf.groupby('identifier').s.apply(lambda x:x.dropna().values)
    obs=np.array([new[i].max()-old[i].max() for i in ids])
    obs_mean=np.array([new[i].mean()-old[i].mean() for i in ids])
    sim_abs=[];sim_unch=[];sim_mean=[]
    for _ in range(4000):
        a=np.array([rng.choice(old[i],5).max()-old[i].max() for i in ids]); sim_abs.append(np.abs(a).mean()); sim_unch.append((a==0).mean())
        b=np.array([rng.choice(old[i],5).mean()-old[i].mean() for i in ids]); sim_mean.append(np.abs(b).mean())
    print(f'  |Δmax| observed {np.abs(obs).mean():.2f} vs noise-only expectation {np.mean(sim_abs):.2f} (95% {np.percentile(sim_abs,2.5):.2f}-{np.percentile(sim_abs,97.5):.2f}); unchanged-max share obs {(obs==0).mean():.2f} vs noise {np.mean(sim_unch):.2f} ({np.percentile(sim_unch,2.5):.2f}-{np.percentile(sim_unch,97.5):.2f})')
    print(f'  |Δmean-of-runs| observed {np.abs(obs_mean).mean():.2f} vs noise {np.mean(sim_mean):.2f} (95% up to {np.percentile(sim_mean,97.5):.2f})')
    t=stats.ttest_rel([new[i].mean() for i in ids],[old[i].mean() for i in ids]); print(f'  paired t on mean-of-runs: mean Δ {obs_mean.mean():+.2f}, t={t.statistic:.2f}, p={t.pvalue:.3f}')
    # --- Qwen truncations / unparsed in new
    bad=kf[kf.s.isna()]; print('  unparsed new runs:',len(bad),bad.finish_reason.value_counts().to_dict(),'| unparsed old:',int(f31.s.isna().sum()))
    # per-answer table of big changes
    big=[(i,old[i].max(),new[i].max()) for i in ids if abs(new[i].max()-old[i].max())>=3]
    print('  answers with |Δmax|>=3:',big)
    # ---- whole Bonus-2-ENG effect of swapping
    for tag,src in (('orig',full),('swap',pd.concat([full[~full.identifier.isin(ids)],kf]))):
        src=src.copy(); src['s']=pd.to_numeric(src.score,errors='coerce')
        mx=src.groupby('identifier').s.max().rename('mx')
        d=g.set_index('identifier').join(mx,how='inner').dropna()
        q=cohen_kappa_score(d.mx.round().astype(int),d.score_TA.astype(int),weights='quadratic')
        print(f'  Bonus2 ENG {tag}: n={len(d)} exact {(d.mx==d.score_TA).mean():.4f} within1 {((d.mx-d.score_TA).abs()<=1).mean():.4f} QWK {q:.4f} MAE {(d.mx-d.score_TA).abs().mean():.3f}')
