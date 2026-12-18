"""Additional tables for the revision: participant flow, per-wave tests, IPV-component sensitivity, Sri Lanka vs India, trauma items."""
import json, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
exec(open('models.py').read().split('# ------------------------------------------------------------------ primary family')[0])
R = json.load(open('results.json'))
fr = pd.read_pickle('fr.pkl')
G = ['Tamil', 'Conflict', 'Australian-born']; W = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
L['hitr'] = (L['trc'] >= 3).astype(float).where(L['trc'].notna())
L['acts'] = L[['emo', 'phy']].max(axis=1, skipna=True).where(L[['emo', 'phy']].notna().any(axis=1))

# ---------- participant flow and dates
base = L[L.wave == 'T1'].groupby('group').ID.nunique()
flow = {}
for w in W:
    for g in G:
        s = L[(L.wave == w) & (L.group == g)]
        dt = s['date'].dropna()
        ty = s['t_years'].dropna()
        flow[f'{w}|{g}'] = dict(n=int(len(s)), pct=float(len(s) / base[g] * 100),
                                date_med=str(dt.median())[:7] if len(dt) else None,
                                date_q1=str(dt.quantile(.25))[:7] if len(dt) else None,
                                date_q3=str(dt.quantile(.75))[:7] if len(dt) else None,
                                date_min=str(dt.min())[:7] if len(dt) else None,
                                date_max=str(dt.max())[:7] if len(dt) else None,
                                n_dated=int(len(dt)),
                                years_med=float(ty.median()) if len(ty) else None)
R['flow'] = flow
for k, v in flow.items():
    print(k, v)
# all-wave participation
nw = L.groupby(['group', 'ID']).size().groupby('group').agg(['mean', lambda x: (x == 6).sum()])
print(nw)
R['waves_completed'] = {g: dict(mean=float(nw.loc[g, 'mean']), all6=int(nw.loc[g, '<lambda_0>'])) for g in G}

# ---------- per-wave prevalence with Wilson CI, chi-square, Monte Carlo permutation p
def wil(k, n):
    z = 1.959964; p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
rng = np.random.default_rng(20261213)
prev = {}
for v in ['ipv', 'psy', 'phy', 'ctrl', 'acts', 'mde', 'core', 'ptsd_full', 'ptsd_sx', 'hitr']:
    for w in W:
        s = L[L.wave == w][['group', v]].dropna()
        if s.empty:
            continue
        row = {}
        for g in G:
            x = s[s.group == g][v]
            n = len(x); k = int((x == 1).sum())
            if n:
                lo, hi = wil(k, n); row[g] = dict(k=k, n=n, pct=k / n * 100, lo=lo * 100, hi=hi * 100)
        tab = pd.crosstab(s.group, s[v])
        if tab.shape[1] == 2 and tab.shape[0] >= 2:
            chi2, p, dof, exp = stats.chi2_contingency(tab, correction=False)
            obs = chi2
            gi = pd.Categorical(s.group).codes; y = s[v].values.astype(int)
            ng = gi.max() + 1; N = len(y); tot1 = y.sum()
            rowtot = np.bincount(gi, minlength=ng)
            E1 = rowtot * tot1 / N; E0 = rowtot * (N - tot1) / N
            cnt = 0; B = 5000
            if exp.min() < 5:
                for _ in range(B):
                    yp = rng.permutation(y)
                    o1 = np.bincount(gi, weights=yp, minlength=ng); o0 = rowtot - o1
                    st = (((o1 - E1) ** 2) / E1).sum() + (((o0 - E0) ** 2) / E0).sum()
                    cnt += st >= obs - 1e-9
                pmc = float((cnt + 1) / (B + 1))
            else:
                pmc = None
            row['test'] = dict(chi2=float(chi2), df=int(dof), p=float(p), p_mc=pmc, min_exp=float(exp.min()))
        prev[f'{v}|{w}'] = row
R['prev'] = prev
for k in ['ipv|T1', 'ipv|T5', 'ipv|T6', 'mde|T1', 'mde|T5', 'mde|T6', 'ptsd_full|T1', 'ptsd_full|T5', 'ptsd_full|T6', 'ptsd_sx|T5', 'hitr|T1']:
    print(k, prev[k].get('test'))

# ---------- H1 by IPV component
L['ctrl_lag'] = np.nan; L['acts_lag'] = np.nan
L = L.sort_values(['ID', 'wn'])
for c in ['ctrl', 'acts', 'phy']:
    L[c + '_lag2'] = L.groupby('ID')[c].shift(1)
comp = {}
for c in ['ctrl', 'acts', 'phy']:
    for o in ['mde', 'ptsd_full']:
        d = L[['ID', 'g', o, o + '_lag', c + '_lag2']].dropna().copy()
        for cc in [o, o + '_lag', c + '_lag2']:
            d[cc] = d[cc].astype(int)
        r = gee(f'{o} ~ {c}_lag2 + C(g) + {o}_lag', d)
        comp[f'{c}_{o}'] = dict(n_obs=len(d), events=int(d[o].sum()), exposed=int(d[c + '_lag2'].sum()), ipv=orci(r, c + '_lag2'))
        print('COMP', c, o, len(d), int(d[o].sum()), int(d[c + '_lag2'].sum()), fmt(comp[f'{c}_{o}']['ipv']))
R['h1_components'] = comp
# check lag equivalence for ipv
L['ipv_lag2'] = L.groupby('ID')['ipv'].shift(1)
print('lag check (ipv_lag vs shift):', float(((L.ipv_lag == L.ipv_lag2) | (L.ipv_lag.isna() & L.ipv_lag2.isna())).mean()))

# ---------- Sri Lanka vs India within the Tamil-speaking group
t = L[L.group == 'Tamil']
sli = {}
for v in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx', 'core']:
    for w in W:
        for c in ['Sri Lanka', 'India']:
            x = t[(t.wave == w) & (t.cob == c)][v].dropna()
            sli[f'{v}|{w}|{c}'] = f'{int((x == 1).sum())}/{len(x)}'
R['srilanka_india'] = sli
for v in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']:
    print(v, ' '.join(f"{w}: SL {sli[f'{v}|{w}|Sri Lanka']} IN {sli[f'{v}|{w}|India']}" for w in W))
b = L[(L.wave == 'T1') & (L.group == 'Tamil')]
R['srilanka_india_base'] = {c: dict(n=int((b.cob == c).sum()), flight=int(b[b.cob == c].refugee_flight_t1.sum()),
                                    war=int(b[b.cob == c].war_civilian_t1.sum()), hitr=int(b[b.cob == c].hitr_t1.sum()),
                                    yrs_aus=float(b[b.cob == c].yrs_aus.mean()), age=float(b[b.cob == c].age.mean()),
                                    rstat=b[b.cob == c].rstat.value_counts().to_dict()) for c in ['Sri Lanka', 'India']}
print(R['srilanka_india_base'])

# ---------- trauma items at T1 by group
d1 = fr['T1'].merge(L[L.wave == 'T1'][['ID', 'group']].rename(columns={'ID': 'STUDYID'}), on='STUDYID')
labels = {1: 'Unarmed civilian in war, revolution, coup or invasion', 2: 'Refugee (fled home to escape danger or persecution)',
          3: 'Kidnapped or held captive', 4: 'Life-threatening motor vehicle accident', 5: 'Other life-threatening accident',
          6: 'Major natural disaster', 7: 'Man-made disaster', 8: 'Life-threatening illness', 9: 'Badly beaten by parents or carers as a child',
          10: 'Mugged, held up or threatened with a weapon', 11: 'Unexpected death of someone very close',
          12: 'Child had a life-threatening illness or injury', 13: 'Someone close was kidnapped, tortured or raped',
          14: 'Saw someone badly injured or killed, or saw a dead body', 15: 'Accidentally caused serious injury or death',
          16: 'Deliberately injured or killed someone', 17: 'Saw atrocities or carnage', 18: 'Other traumatic event', 19: 'Event not wished to disclose'}
cols = {}
for c in d1.columns:
    for i in range(1, 20):
        if c.startswith(f'8_{i}') and not c.startswith(f'8_{i}0') and not c.startswith(f'8_{i}1') or c == f'8_{i}':
            pass
trc_items = {}
import re
for i in range(1, 20):
    cand = [c for c in d1.columns if re.match(rf'^8_{i}[A-Za-z]', c) and 'UNEMP' not in c.upper()]
    trc_items[i] = cand[0] if cand else None
print(trc_items)
ti = {}
for i, c in trc_items.items():
    if c is None:
        continue
    row = {}
    for g in G:
        x = pd.to_numeric(d1[d1.group == g][c], errors='coerce')
        x = x[x.isin([0, 1])]
        row[g] = f'{int((x == 1).sum())}/{len(x)} ({(x == 1).mean() * 100:.1f})'
    ti[f'{i}. {labels[i]}'] = row
R['trauma_items_T1'] = ti
for k, v in ti.items():
    print(k, v)
json.dump(R, open('results.json', 'w'), indent=1)
