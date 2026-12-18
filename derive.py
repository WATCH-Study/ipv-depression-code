"""Build the person-wave analytic dataset for the Tamil-speaking IPV paper (NSW sites, T1-T6).
All definitions follow the questionnaire DATA LAYOUT sheets and the published WATCH IPV scheme
(WHO VAW 15 items: 8 psychological DV7-DV14, 7 physical DV15-DV21).
"""
import os, pickle, re
import numpy as np, pandas as pd
from load import DATA_DIR

WAVES = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
WN = {w: i + 1 for i, w in enumerate(WAVES)}
N = lambda s: pd.to_numeric(s, errors='coerce')

CONFLICT = {'Iraq', 'Syria', 'Lebanon', 'Sudan', 'South Sudan', 'Somalia', 'Afghanistan', 'Iran',
            'Yemen', 'Libya', 'Eritrea', 'Egypt', 'Jordan', 'Kuwait', 'Saudi Arabia', 'Morocco'}
GULF_ETC = {'Kuwait', 'Saudi Arabia', 'Jordan', 'Egypt', 'Morocco'}
PSY = [f'DV{i}' for i in range(7, 15)]      # 8 psychological items (6 controlling + 2 emotional)
CTRL = [f'DV{i}' for i in range(7, 13)]
EMO = ['DV13', 'DV14']
PHY = [f'DV{i}' for i in range(15, 22)]     # 7 physical items incl. weapon threat/attack
TRM = [f'8_{i}TRMY' for i in range(1, 20)]  # woman's own 19-item inventory (T1, T4, T5, T6)
TRM_CONFLICT = ['8_1TRMY', '8_2TRMY', '8_17TRMY']
TRM_IPV_OVERLAP = ['8_10TRMY', '8_18TRMY', '8_19TRMY']


def norm_cob(x):
    s = str(x).strip().title()
    return 'Sri Lanka' if s.replace(' ', '').lower() in ('srilanka', 'sirlanka') else s


def parse_age(s):
    s = str(s).lower().strip()
    if not s or s == 'nan' or any(k in s for k in ('miscarr', 'still', 'deceas', 'passed', 'died', 'hour')):
        return np.nan
    y = re.search(r'(\d+(?:\.\d+)?)\s*(?:y|yr|yrs|year|years|eyars)', s)
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:m\b|mo|month|months|monhs|mths|monthss)', s)
    if y is None and m is None:
        return np.nan
    return (float(y.group(1)) if y else 0.0) + (float(m.group(1)) / 12 if m else 0.0)


def anyitem(df, cols, min_valid):
    x = df[[c for c in cols if c in df.columns]].apply(N)
    x = x.mask(x.isin([888, 999]))
    nv = x.notna().sum(axis=1)
    out = (x == 1).any(axis=1).astype(float)
    out[nv < min_valid] = np.nan
    return out.values, (x == 1).sum(axis=1).where(nv >= min_valid).values


def build():
    fr = pickle.load(open('fr.pkl', 'rb'))
    t1 = fr['T1']
    # ---- group assignment (fixed at baseline) ----
    t6t = pd.read_excel(os.path.join(DATA_DIR, 'T6_Database_Sydney_Tamil.xlsx'), sheet_name='DATA ENTRY')
    tamil = set(N(t6t['STUDYID']).dropna().astype(int))
    for w in ['T1', 'T4', 'T5']:
        d = fr[w]
        tamil |= set(d.loc[d['1_18LANG1'].astype(str).str.lower().str.strip() == 'tamil', 'STUDYID'])
        sec = (d['1_18LANG2'].astype(str).str.lower().str.strip() == 'tamil') & \
              d['1_11COB'].map(norm_cob).isin(['Sri Lanka', 'India'])
        tamil |= set(d.loc[sec, 'STUDYID'])
    cob = t1.set_index('STUDYID')['1_11COB'].map(norm_cob).to_dict()

    def grp(i):
        if i in tamil:
            return 'Tamil'
        c = cob.get(i, '')
        if c == 'Australia':
            return 'Australian-born'
        if c in CONFLICT:
            return 'Conflict'
        return 'Other'

    rows = []
    for w in WAVES:
        d = fr[w]
        d = d[(d['INTSTATUS'] == 1) & (d['6_1MOOD'].notna() | d['DV7'].notna())].copy()
        o = pd.DataFrame({'ID': d['STUDYID'].values})
        o['wave'] = w
        o['wn'] = WN[w]
        # IPV, published WATCH scheme
        o['psy'], o['psy_n'] = anyitem(d, PSY, 1)
        o['ctrl'], _ = anyitem(d, CTRL, 1)
        o['emo'], _ = anyitem(d, EMO, 1)
        o['phy'], o['phy_n'] = anyitem(d, PHY, 1)
        o['ipv'], _ = anyitem(d, PSY + PHY, 1)
        sx = N(d['DV23']).mask(N(d['DV23']).isin([888, 999]))
        o['dv23'] = sx.values
        # Depression, MINI module A
        it = d[[f'6_{i}MOOD' for i in range(1, 10)]].apply(N)
        it = it.mask(it.isin([888, 999]))
        scr = ((it['6_1MOOD'] == 1) | (it['6_2MOOD'] == 1))
        scr_na = it[['6_1MOOD', '6_2MOOD']].isna().all(axis=1)
        cnt = (it == 1).sum(axis=1)
        nval = it.notna().sum(axis=1)
        mde = pd.Series(np.where(~scr, 0.0, np.where(cnt >= 5, 1.0, np.where(nval >= 8, 0.0, np.nan))), index=d.index)
        mde[scr_na] = np.nan
        o['mde'] = mde.values
        o['core'] = np.where(scr_na, np.nan, scr.astype(float))      # depressed mood or anhedonia >= 2 weeks
        o['mde_flag'] = N(d['6_9MOODY']).where(scr, 0).values
        # PTSD, MINI module H (DSM-IV)
        p = {k: N(d[c]).values for k, c in zip(['A1', 'A2', 'B', 'C', 'D', 'F'],
                                                ['9_1PTSD1', '9_2PTSD2', '9_3PTSD3', '9_4PTSDY', '9_5PTSDY', '9_6PTSD6'])}
        a1 = p['A1']

        def ptsd(keys):
            ok = np.ones(len(d), bool)
            for k in keys:
                ok &= (p[k] == 1)
            res = ok.astype(float)
            res[np.isnan(a1)] = np.nan
            return res
        o['ptsd_full'] = ptsd(['A1', 'A2', 'B', 'C', 'D', 'F'])
        o['ptsd_sx'] = ptsd(['A1', 'A2', 'B', 'C', 'D'])
        o['ptsd_orig'] = ptsd(['A1', 'A2', 'C', 'D'])
        # Trauma: woman's own inventory only (T2 Section 8 is the partner module; T3 not administered)
        if w in ('T1', 'T4', 'T5', 'T6'):
            x = d[TRM].apply(N)
            x = x.mask(x.isin([888, 999]))
            nv = x.notna().sum(axis=1)
            o['trc'] = (x == 1).sum(axis=1).where(nv >= 15).values
            o['trc_noipv'] = (x[[c for c in TRM if c not in TRM_IPV_OVERLAP]] == 1).sum(axis=1).where(nv >= 15).values
            o['tr_conflict'] = (x[TRM_CONFLICT] == 1).any(axis=1).astype(float).where(nv >= 15).values
            o['refugee_flight'] = (x['8_2TRMY'] == 1).astype(float).where(x['8_2TRMY'].notna()).values
            o['war_civilian'] = (x['8_1TRMY'] == 1).astype(float).where(x['8_1TRMY'].notna()).values
        else:
            for c in ['trc', 'trc_noipv', 'tr_conflict', 'refugee_flight', 'war_civilian']:
                o[c] = np.nan
        # Partnership (DV2: 1 never married, 2 widowed, 3 divorced, 4 separated, 5 married, 6 de facto)
        mar = N(d['DV2_MAR']).values
        o['partnered'] = np.where(np.isnan(mar), np.nan, np.isin(mar, [5, 6]).astype(float))
        # Pregnancy: T1 all antenatal; T2 approx 6 months postnatal; T3-T6 asked directly
        if 'CURRPREG' in d.columns:
            o['preg'] = N(d['CURRPREG']).values
        else:
            o['preg'] = 1.0 if w == 'T1' else 0.0
        o['ra'] = N(d['RA']).values
        o['privacy'] = N(d['4_DVPRIV']).values
        o['date'] = pd.to_datetime(d['DATE'], errors='coerce').values if 'DATE' in d.columns else pd.NaT
        o['childage'] = d['CHLDAGE'].map(parse_age).values if 'CHLDAGE' in d.columns else np.nan
        rows.append(o)
    L = pd.concat(rows, ignore_index=True)
    L['group'] = L['ID'].map(grp)
    L['cob'] = L['ID'].map(cob)

    # ---- time since baseline (years) ----
    plaus = {'T2': (0.3, 1.6), 'T3': (1.2, 4.5), 'T4': (2.5, 6.0), 'T5': (4.0, 8.5), 'T6': (5.5, 10.0)}
    for w, (lo, hi) in plaus.items():
        m = (L.wave == w) & ~L.childage.between(lo, hi)
        L.loc[m, 'childage'] = np.nan
    # birth date estimated from date - child age where both present; median per woman
    L['bdate'] = L['date'] - pd.to_timedelta(L['childage'] * 365.25, unit='D')
    bd = L.groupby('ID')['bdate'].median()
    L['bdate_p'] = L['ID'].map(bd)
    L['t_years'] = np.where(L.wave == 'T1', 0.0, L['childage'] + 0.46)
    fill = (L.wave != 'T1') & L.t_years.isna() & L.date.notna() & L.bdate_p.notna()
    L.loc[fill, 't_years'] = ((L.loc[fill, 'date'] - L.loc[fill, 'bdate_p']).dt.days / 365.25 + 0.46).values
    med = L[L.wave != 'T1'].groupby('wave')['t_years'].median()
    m = L.t_years.isna()
    L.loc[m, 't_years'] = L.loc[m, 'wave'].map(med).fillna(0.0)
    L['date_est'] = L['date']
    m = (L.wave == 'T1') & L.bdate_p.notna()
    L.loc[m, 'date_est'] = L.loc[m, 'bdate_p'] - pd.to_timedelta(0.46 * 365.25, unit='D')
    L['covid'] = ((L['date_est'] >= '2020-03-15') & (L['date_est'] <= '2021-12-31')).astype(float)
    L.loc[L['date_est'].isna(), 'covid'] = np.where(L.loc[L['date_est'].isna(), 'wave'] == 'T4', 1.0, 0.0)

    # ---- baseline covariates ----
    b = t1.set_index('STUDYID')
    L['age'] = L['ID'].map(N(b['1_9AGE']))
    edu = N(b['1_21EDUC'])
    L['postschool'] = L['ID'].map(((edu >= 1) & (edu <= 7)).astype(float).where(edu.notna()))
    inc = N(b['1_6FINCOM'])
    L['govinc'] = L['ID'].map((inc == 3).astype(float).where(inc.notna() & (inc != 888)))
    rs = N(b['1_14RSTAT'])
    L['rstat'] = L['ID'].map(rs)
    L['yrs_aus'] = L['ID'].map(N(b['1_15LORA']))
    ms = N(b['1_10MSTAT'])
    L['partnered_t1'] = L['ID'].map(ms.isin([5, 6]).astype(float).where(ms.notna()))
    base = L[L.wave == 'T1'].set_index('ID')
    for c in ['trc', 'trc_noipv', 'tr_conflict', 'refugee_flight', 'war_civilian']:
        L[c + '_t1'] = L['ID'].map(base[c])
    L['hitr_t1'] = (L['trc_t1'] >= 3).astype(float).where(L['trc_t1'].notna())
    L['hitr_noipv_t1'] = (L['trc_noipv_t1'] >= 3).astype(float).where(L['trc_noipv_t1'].notna())

    L = L[L.group.isin(['Tamil', 'Conflict', 'Australian-born'])].copy()
    L = L.sort_values(['ID', 'wn']).reset_index(drop=True)
    # lags (previous observed wave)
    for v in ['ipv', 'psy', 'phy', 'mde', 'core', 'ptsd_full', 'ptsd_sx', 'ptsd_orig', 't_years', 'wn', 'partnered']:
        L[v + '_lag'] = L.groupby('ID')[v].shift(1)
    L['lag_len'] = L['t_years'] - L['t_years_lag']
    L['consec'] = (L['wn'] - L['wn_lag'] == 1).astype(float)
    return L


if __name__ == '__main__':
    L = build()
    L.to_pickle('long.pkl')
    print(L.groupby('group')['ID'].nunique())
    print(L.groupby(['wave', 'group']).size().unstack())
