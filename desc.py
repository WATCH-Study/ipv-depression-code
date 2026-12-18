import pandas as pd, numpy as np
from scipy import stats
L=pd.read_pickle('long.pkl')
L['hitr']=(L['trc']>=3).astype(float).where(L['trc'].notna())
G=['Tamil','Conflict','Australian-born']; W=['T1','T2','T3','T4','T5','T6']
def wil(k,n):
    if n==0: return (np.nan,np.nan)
    z=1.959964; p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)
def cell(v,w,g):
    s=L[(L.wave==w)&(L.group==g)][v].dropna()
    n=len(s); k=int((s==1).sum())
    if n==0: return ''
    lo,hi=wil(k,n); return f"{k}/{n} ({k/n*100:.1f}; {lo*100:.1f}-{hi*100:.1f})"
for v in ['ipv','psy','phy','emo','mde','core','ptsd_full','ptsd_sx','ptsd_orig','hitr','dv23']:
    print('=====',v)
    for w in W:
        print(f"  {w}", ' | '.join(f"{g[:4]} {cell(v,w,g):<26}" for g in G))
