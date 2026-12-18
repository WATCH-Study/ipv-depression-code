"""All inferential models for the revision. Writes results to results.json and prints a log."""
import json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')

L = pd.read_pickle('long.pkl')
L['g'] = pd.Categorical(L['group'], categories=['Australian-born', 'Conflict', 'Tamil'])
L['wave_c'] = pd.Categorical(L['wave'], categories=['T1', 'T2', 'T3', 'T4', 'T5', 'T6'])
L['sl_born'] = (L['cob'] == 'Sri Lanka').astype(int)
FAM = sm.families.Binomial()
R = {}


def gee(formula, data, cov='bias_reduced', weights=None, cs=None):
    cs = cs or sm.cov_struct.Exchangeable()
    m = smf.gee(formula, 'ID', data, cov_struct=cs, family=FAM, weights=weights)
    return m.fit(cov_type=cov, maxiter=200)


def orci(res, term):
    b, se, p = res.params[term], res.bse[term], res.pvalues[term]
    return dict(OR=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                p=float(p), b=float(b), se=float(se))


def wald(res, prefix):
    terms = [t for t in res.params.index if prefix in t]
    Rm = np.zeros((len(terms), len(res.params)))
    for i, t in enumerate(terms):
        Rm[i, list(res.params.index).index(t)] = 1
    w = res.wald_test(Rm, scalar=True)
    return dict(chi2=float(np.squeeze(w.statistic)), df=len(terms), p=float(np.squeeze(w.pvalue)))


def fmt(d):
    return f"OR {d['OR']:.2f} ({d['lo']:.2f}-{d['hi']:.2f}) p={d['p']:.4f}"


def lagdata(outcome, extra=(), df=None):
    df = L if df is None else df
    cols = ['ID', 'g', 'group', outcome, outcome + '_lag', 'ipv_lag'] + list(extra)
    d = df[cols].dropna().copy()
    for c in [outcome, outcome + '_lag', 'ipv_lag']:
        d[c] = d[c].astype(int)
    return d


def events(d, outcome):
    return int(d[outcome].sum())


# ------------------------------------------------------------------ primary family
OUT = {'mde': 'Current MDE (MINI)', 'ptsd_full': 'Current PTSD (full MINI algorithm)'}
for o in ['mde', 'ptsd_full', 'core', 'ptsd_sx']:
    d = lagdata(o)
    main = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d)
    main_rob = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d, cov='robust')
    try:
        inter = gee(f'{o} ~ ipv_lag * C(g) + {o}_lag', d)
        wi = wald(inter, 'ipv_lag:C(g)')
    except Exception as e:
        wi = dict(error=str(e))
    R[f'primary_{o}'] = dict(n_obs=len(d), n_id=int(d.ID.nunique()), events=events(d, o),
                             ipv=orci(main, 'ipv_lag'), ipv_robust=orci(main_rob, 'ipv_lag'),
                             prior=orci(main, f'{o}_lag'),
                             conflict=orci(main, 'C(g)[T.Conflict]'), tamil=orci(main, 'C(g)[T.Tamil]'),
                             interaction=wi)
    print(o, 'n', len(d), 'ids', d.ID.nunique(), 'events', events(d, o), '| IPV', fmt(R[f'primary_{o}']['ipv']),
          '| robust', fmt(R[f'primary_{o}']['ipv_robust']), '| interaction', wi)

# ------------------------------------------------------------------ adjusted lagged models
ADJ = ['wave_c', 'lag_len', 'age', 'postschool', 'govinc', 'partnered', 'preg', 'trc_t1']
for o in ['mde', 'ptsd_full']:
    d = lagdata(o, extra=ADJ)
    d['preg'] = d['preg'].astype(int)
    f = f'{o} ~ ipv_lag + C(g) + {o}_lag + C(wave_c) + lag_len + age + postschool + govinc + partnered + preg + trc_t1'
    try:
        res = gee(f, d)
        R[f'adjusted_{o}'] = dict(n_obs=len(d), n_id=int(d.ID.nunique()), events=events(d, o),
                                  ipv=orci(res, 'ipv_lag'),
                                  covars={t: orci(res, t) for t in res.params.index if t not in ('Intercept',)})
        print('ADJ', o, len(d), events(d, o), fmt(R[f'adjusted_{o}']['ipv']))
    except Exception as e:
        R[f'adjusted_{o}'] = dict(error=str(e)); print('ADJ', o, 'failed', e)
    # same sample, minimal model, for comparison
    res0 = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d)
    R[f'adjusted_{o}']['ipv_min_same_sample'] = orci(res0, 'ipv_lag')
    # + covid period instead of nothing
    d2 = lagdata(o, extra=ADJ + ['covid'])
    try:
        res2 = gee(f + ' + covid', d2)
        R[f'adjusted_{o}']['ipv_plus_covid'] = orci(res2, 'ipv_lag')
        R[f'adjusted_{o}']['covid'] = orci(res2, 'covid')
    except Exception as e:
        R[f'adjusted_{o}']['ipv_plus_covid'] = dict(error=str(e))

# ------------------------------------------------------------------ trauma adjustment, same sample
for o in ['mde']:
    d = lagdata(o, extra=['hitr_t1', 'trc_t1', 'hitr_noipv_t1', 'trc_noipv_t1'])
    base = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d)
    out = dict(n_obs=len(d), n_id=int(d.ID.nunique()), events=events(d, o), base=orci(base, 'ipv_lag'))
    for tv in ['hitr_t1', 'trc_t1', 'hitr_noipv_t1', 'trc_noipv_t1']:
        r = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag + {tv}', d)
        out[tv] = dict(ipv=orci(r, 'ipv_lag'), trauma=orci(r, tv),
                       atten_pct=float((base.params['ipv_lag'] - r.params['ipv_lag']) / base.params['ipv_lag'] * 100))
    R['trauma_adjust_mde'] = out
    print('TRAUMA', out['n_obs'], fmt(out['base']), {k: (fmt(v['ipv']), round(v['atten_pct'], 1), fmt(v['trauma'])) for k, v in out.items() if isinstance(v, dict) and 'ipv' in v})

# ------------------------------------------------------------------ stratified lagged models
for o in ['mde', 'ptsd_full', 'core', 'ptsd_sx']:
    for gname in ['Tamil', 'Conflict', 'Australian-born']:
        d = lagdata(o)
        d = d[d.group == gname]
        ev_exp = int(d.loc[d.ipv_lag == 1, o].sum()); n_exp = int((d.ipv_lag == 1).sum())
        ev_un = int(d.loc[d.ipv_lag == 0, o].sum()); n_un = int((d.ipv_lag == 0).sum())
        key = f'strat_{o}_{gname}'
        R[key] = dict(n_obs=len(d), n_id=int(d.ID.nunique()), events=events(d, o),
                      ev_exposed=ev_exp, n_exposed=n_exp, ev_unexposed=ev_un, n_unexposed=n_un)
        try:
            if d[o].sum() < 3 or min(n_exp, n_un) == 0 or ev_exp == 0:
                raise ValueError('too few events')
            r = gee(f'{o} ~ ipv_lag + {o}_lag', d)
            R[key]['ipv'] = orci(r, 'ipv_lag')
            print('STRAT', o, gname, len(d), events(d, o), f'{ev_exp}/{n_exp} vs {ev_un}/{n_un}', fmt(R[key]['ipv']))
        except Exception as e:
            R[key]['ipv'] = None
            print('STRAT', o, gname, len(d), events(d, o), f'{ev_exp}/{n_exp} vs {ev_un}/{n_un}', 'not estimable', e)

# ------------------------------------------------------------------ trajectories: group x wave
for o in ['ipv', 'psy', 'phy', 'mde', 'core', 'ptsd_full', 'ptsd_sx']:
    d = L[['ID', 'g', 'group', 'wave_c', 't_years', o]].dropna().copy()
    d[o] = d[o].astype(int)
    res = {}
    try:
        r = gee(f'{o} ~ C(wave_c) * C(g)', d)
        res['gxw_categorical'] = wald(r, ':C(g)')
    except Exception as e:
        res['gxw_categorical'] = dict(error=str(e)[:80])
    try:
        r = gee(f'{o} ~ t_years * C(g)', d)
        res['gxt_linear'] = wald(r, 't_years:C(g)')
        res['tamil_vs_aus_slope'] = orci(r, 't_years:C(g)[T.Tamil]')
        res['conflict_vs_aus_slope'] = orci(r, 't_years:C(g)[T.Conflict]')
    except Exception as e:
        res['gxt_linear'] = dict(error=str(e)[:80])
    for gname in ['Tamil', 'Conflict', 'Australian-born']:
        dg = d[d.group == gname]
        try:
            r = gee(f'{o} ~ t_years', dg)
            res[f'slope_{gname}'] = orci(r, 't_years')
        except Exception as e:
            res[f'slope_{gname}'] = dict(error=str(e)[:80])
    R[f'traj_{o}'] = res
    print('TRAJ', o, {k: (v.get('p') if isinstance(v, dict) else v) for k, v in res.items()})
    print('     slopes per year:', {k: fmt(v) for k, v in res.items() if k.startswith('slope') and 'OR' in v})

# ------------------------------------------------------------------ sensitivity: Sri Lankan-born only, Gulf exclusion, individual exposure
def subset_runs(tag, df):
    out = {}
    for o in ['mde', 'ptsd_full']:
        d = lagdata(o, df=df)
        try:
            r = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d)
            out[f'H_{o}'] = dict(n_obs=len(d), events=events(d, o), ipv=orci(r, 'ipv_lag'))
        except Exception as e:
            out[f'H_{o}'] = dict(error=str(e)[:80])
        try:
            ri = gee(f'{o} ~ ipv_lag * C(g) + {o}_lag', d)
            out[f'H_{o}']['interaction'] = wald(ri, 'ipv_lag:C(g)')
        except Exception as e:
            out[f'H_{o}']['interaction'] = dict(error=str(e)[:80])
    for o in ['ipv', 'mde', 'ptsd_sx', 'ptsd_full']:
        d = df[['ID', 'g', 'group', 'wave_c', 't_years', o]].dropna().copy()
        d[o] = d[o].astype(int)
        try:
            r = gee(f'{o} ~ t_years * C(g)', d)
            out[f'traj_{o}'] = dict(gxt=wald(r, 't_years:C(g)'))
        except Exception as e:
            out[f'traj_{o}'] = dict(gxt=dict(error=str(e)[:80]))
        dt = d[d.group == 'Tamil']
        try:
            r = gee(f'{o} ~ t_years', dt)
            out[f'traj_{o}']['tamil_slope'] = orci(r, 't_years')
        except Exception as e:
            out[f'traj_{o}']['tamil_slope'] = dict(error=str(e)[:80])
    R[f'sens_{tag}'] = out
    print('SENS', tag, json.dumps({k: {kk: (round(vv['OR'], 2), round(vv['p'], 4)) if isinstance(vv, dict) and 'OR' in vv else (vv.get('p') if isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in out.items()}, default=str))


subset_runs('srilanka_only', L[(L.group != 'Tamil') | (L.cob == 'Sri Lanka')])
subset_runs('exclude_gulf', L[~L.cob.isin(['Kuwait', 'Saudi Arabia', 'Jordan', 'Egypt', 'Morocco'])])
# individual conflict exposure: conflict-group membership requires self-reported refugee flight or war exposure at T1
ind = L[(L.group != 'Conflict') | (L.tr_conflict_t1 == 1)]
subset_runs('conflict_by_exposure', ind)
subset_runs('consecutive_waves', L[(L.consec == 1) | L.ipv_lag.isna()])
subset_runs('partnered_only', L[(L.partnered == 1)])

# ------------------------------------------------------------------ attrition: retained vs lost at T5, by group
ret = set(L.loc[L.wave == 'T5', 'ID'])
b = L[L.wave == 'T1'].copy()
b['retained'] = b.ID.isin(ret).astype(int)
att = {}
for gname in ['Tamil', 'Conflict', 'Australian-born']:
    x = b[b.group == gname]
    row = {}
    for v in ['ipv', 'mde', 'core', 'ptsd_sx', 'hitr_t1', 'partnered_t1', 'postschool', 'govinc']:
        a = x[x.retained == 1][v].dropna(); l = x[x.retained == 0][v].dropna()
        tab = np.array([[a.sum(), len(a) - a.sum()], [l.sum(), len(l) - l.sum()]])
        from scipy import stats
        p = stats.fisher_exact(tab)[1] if tab.min() >= 0 and len(a) and len(l) else np.nan
        row[v] = dict(ret=f'{int(a.sum())}/{len(a)}', lost=f'{int(l.sum())}/{len(l)}',
                      ret_pct=float(a.mean() * 100) if len(a) else None, lost_pct=float(l.mean() * 100) if len(l) else None, p=float(p))
    a = x[x.retained == 1]['age']; l = x[x.retained == 0]['age']
    row['age'] = dict(ret=float(a.mean()), lost=float(l.mean()), p=float(stats.ttest_ind(a.dropna(), l.dropna())[1]) if len(l.dropna()) > 1 else None)
    row['n_ret'] = int(x.retained.sum()); row['n'] = len(x)
    att[gname] = row
R['attrition_T5'] = att
print('ATTRITION', json.dumps({g: {k: (v if not isinstance(v, dict) else (v.get('ret'), v.get('lost'), round(v['p'], 3) if v.get('p') is not None else None)) for k, v in r.items()} for g, r in att.items()}, default=str))

# ------------------------------------------------------------------ IPW for attrition (monotone-ish: observed at t given observed at previous wave)
Lw = L.copy()
waves = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
allids = L[L.wave == 'T1'][['ID', 'g', 'group', 'age', 'postschool', 'govinc', 'trc_t1']].drop_duplicates('ID')
prev = L[L.wave == 'T1'].set_index('ID')
weights = {i: 1.0 for i in allids.ID}
wcol = []
cum = pd.Series(1.0, index=allids.ID)
for k in range(1, 6):
    w, wp = waves[k], waves[k - 1]
    obs_prev = L[L.wave == wp].set_index('ID')
    obs_now = set(L[L.wave == w].ID)
    d = obs_prev[['group', 'ipv', 'mde', 'age', 'postschool', 'govinc', 'trc_t1']].copy()
    d['stay'] = d.index.isin(obs_now).astype(int)
    d = d.dropna()
    m = smf.logit('stay ~ C(group) + ipv + mde + age + postschool + govinc + trc_t1', d).fit(disp=0)
    ps = m.predict(d).clip(0.05, 1)
    marg = d['stay'].mean()
    sw = (marg / ps).reindex(cum.index)
    cum = cum * sw.fillna(1.0)
    for i in obs_now:
        weights[(i, w)] = float(cum.get(i, 1.0))
Lw['ipw'] = [1.0 if w == 'T1' else weights.get((i, w), 1.0) for i, w in zip(Lw.ID, Lw.wave)]
Lw['ipw'] = Lw['ipw'].clip(upper=Lw['ipw'].quantile(0.99))
ipw = {}
for o in ['mde', 'ptsd_full']:
    d = Lw[['ID', 'g', 'group', o, o + '_lag', 'ipv_lag', 'ipw']].dropna().copy()
    for c in [o, o + '_lag', 'ipv_lag']:
        d[c] = d[c].astype(int)
    r = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d, cov='robust', weights=d['ipw'].values, cs=sm.cov_struct.Independence())
    ipw[o] = dict(n_obs=len(d), ipv=orci(r, 'ipv_lag'))
    print('IPW', o, fmt(ipw[o]['ipv']))
for o in ['ipv', 'mde', 'ptsd_sx']:
    d = Lw[['ID', 'g', 'group', 't_years', o, 'ipw']].dropna().copy(); d[o] = d[o].astype(int)
    r = gee(f'{o} ~ t_years * C(g)', d, cov='robust', weights=d['ipw'].values, cs=sm.cov_struct.Independence())
    ipw['traj_' + o] = dict(gxt=wald(r, 't_years:C(g)'))
    dt = d[d.group == 'Tamil']
    r = gee(f'{o} ~ t_years', dt, cov='robust', weights=dt['ipw'].values, cs=sm.cov_struct.Independence())
    ipw['traj_' + o]['tamil_slope'] = orci(r, 't_years')
    print('IPW traj', o, ipw['traj_' + o])
R['ipw'] = ipw
R['ipw_weight_summary'] = dict(min=float(Lw.ipw.min()), max=float(Lw.ipw.max()), mean=float(Lw[Lw.wave != 'T1'].ipw.mean()))

# ------------------------------------------------------------------ within-person change, Tamil
T = L[L.group == 'Tamil']
w1 = T[T.wave == 'T1'].set_index('ID'); w5 = T[T.wave == 'T5'].set_index('ID'); w6 = T[T.wave == 'T6'].set_index('ID')
both5 = w1.index.intersection(w5.index)
both6 = w1.index.intersection(w6.index)
wp = {}
for v in ['ipv', 'mde', 'ptsd_sx', 'ptsd_full']:
    a = w1.loc[both5, v]; c = w5.loc[both5, v]
    wp[v + '_T1T5'] = dict(n=int(len(both5)), t1=int(a.sum()), t5=int(c.sum()))
    a = w1.loc[both6, v]; c = w6.loc[both6, v]
    wp[v + '_T1T6'] = dict(n=int(len(both6)), t1=int(a.sum()), t6=int(c.sum()))
# women reporting IPV at T5: any earlier report?
ipv5 = w5[w5.ipv == 1].index
earlier = T[(T.wave.isin(['T1', 'T2', 'T3', 'T4'])) & (T.ID.isin(ipv5))].groupby('ID')['ipv'].max()
wp['ipv_T5_cases'] = int(len(ipv5))
wp['ipv_T5_none_earlier'] = int((earlier.reindex(ipv5).fillna(0) == 0).sum())
wp['ipv_T5_cases_srilanka'] = int((T[(T.wave == 'T5') & (T.ipv == 1)].cob == 'Sri Lanka').sum())
# completers T1..T5 all observed
cnt = T.groupby('ID').wave.apply(set)
comp = [i for i, s in cnt.items() if {'T1', 'T2', 'T3', 'T4', 'T5'} <= s]
wp['completers_T1_T5_n'] = len(comp)
wp['completers_ipv_by_wave'] = {w: f"{int(T[(T.ID.isin(comp)) & (T.wave == w)].ipv.sum())}/{len(comp)}" for w in ['T1', 'T2', 'T3', 'T4', 'T5']}
wp['completers_mde_by_wave'] = {w: f"{int(T[(T.ID.isin(comp)) & (T.wave == w)].mde.sum())}/{len(comp)}" for w in ['T1', 'T2', 'T3', 'T4', 'T5']}
wp['completers_ptsdsx_by_wave'] = {w: f"{int(T[(T.ID.isin(comp)) & (T.wave == w)].ptsd_sx.sum())}/{len(comp)}" for w in ['T1', 'T2', 'T3', 'T4', 'T5']}
R['within_person_tamil'] = wp
print('WITHIN', json.dumps(wp))

json.dump(R, open('results.json', 'w'), indent=1, default=str)
print('saved')
