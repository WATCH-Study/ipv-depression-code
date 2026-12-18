"""Refit adjusted lagged models with wave coded on T2-T6 only (T1 never appears as an outcome wave)."""
import json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
exec(open('models.py').read().split('# ------------------------------------------------------------------ primary family')[0])
R = json.load(open('results.json'))
L['wave_f'] = pd.Categorical(L['wave'], categories=['T2', 'T3', 'T4', 'T5', 'T6'])
ADJ = ['wave_f', 'lag_len', 'age', 'postschool', 'govinc', 'partnered', 'preg', 'trc_t1']
for o in ['mde', 'ptsd_full', 'core', 'ptsd_sx']:
    d = lagdata(o, extra=ADJ)
    d['preg'] = d['preg'].astype(int)
    f = f'{o} ~ ipv_lag + C(g) + {o}_lag + C(wave_f) + lag_len + age + postschool + govinc + partnered + preg + trc_t1'
    res = gee(f, d)
    out = dict(n_obs=len(d), n_id=int(d.ID.nunique()), events=events(d, o), ipv=orci(res, 'ipv_lag'),
               covars={t: orci(res, t) for t in res.params.index if t != 'Intercept'})
    res0 = gee(f'{o} ~ ipv_lag + C(g) + {o}_lag', d)
    out['ipv_min_same_sample'] = orci(res0, 'ipv_lag')
    d2 = lagdata(o, extra=ADJ + ['covid']); d2['preg'] = d2['preg'].astype(int)
    try:
        res2 = gee(f + ' + covid', d2)
        out['ipv_plus_covid'] = orci(res2, 'ipv_lag'); out['covid'] = orci(res2, 'covid')
    except Exception as e:
        out['ipv_plus_covid'] = dict(error=str(e)[:80])
    try:
        ri = gee(f.replace('ipv_lag + C(g)', 'ipv_lag * C(g)'), d)
        out['interaction'] = wald(ri, 'ipv_lag:C(g)')
    except Exception as e:
        out['interaction'] = dict(error=str(e)[:80])
    R[f'adjusted_{o}'] = out
    print(o, len(d), events(d, o), fmt(out['ipv']), '| min same', fmt(out['ipv_min_same_sample']),
          '| +covid', fmt(out['ipv_plus_covid']) if 'OR' in out['ipv_plus_covid'] else out['ipv_plus_covid'],
          '| int', out['interaction'])
    for t, v in out['covars'].items():
        print('    ', t, fmt(v))
json.dump(R, open('results.json', 'w'), indent=1)
