import json, numpy as np, pandas as pd
R = json.load(open('results.json')); L = pd.read_pickle('long.pkl'); fr = pd.read_pickle('fr.pkl')
G = ['Tamil', 'Conflict', 'Australian-born']; LAB = {'Tamil': 'Tamil-speaking', 'Conflict': 'Refugee/conflict-affected', 'Australian-born': 'Australian-born'}
W = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
D = '–'
def ci(d): return f"{d['OR']:.2f} ({d['lo']:.2f}{D}{d['hi']:.2f})"
def pv(p):
    if p is None: return ''
    if p < 0.001: return '<0.001'
    return f'{p:.3f}' if p < 0.1 else f'{p:.2f}'
T = []
# S1 flow
F = R['flow']; lagmed = L.groupby('wave').lag_len.median(); lagq = L.groupby('wave').lag_len.quantile([.25, .75]).unstack()
rows = []
for w in W:
    r = [w]
    for g in G:
        f = F[f'{w}|{g}']
        dt = 'not recorded' if f['date_med'] is None else f"{f['date_med']} ({f['date_q1']} to {f['date_q3']})"
        r += [f"{f['n']} ({f['pct']:.0f}%)", dt, f"{f['years_med']:.1f}"]
    r.append('' if w == 'T1' else f"{lagmed[w]:.2f} ({lagq.loc[w, 0.25]:.2f}{D}{lagq.loc[w, 0.75]:.2f})")
    rows.append(r)
hdr = ['Wave'] + sum([[f'{LAB[g]}: n (% of baseline)', 'Median date (IQR)', 'Median years since T1'] for g in G], []) + ['Years since previous interview, median (IQR)']
T.append(dict(title='Supplementary Table S1. Participant flow and timing of interviews by wave and group, New South Wales sites.', header=hdr, rows=rows,
              note='Interview dates were not recorded in the baseline (T1) dataset; baseline interviews took place at 12 to 20 weeks’ gestation in 2015 to 2016. Years since baseline were derived from the child’s age at interview plus the median gestational interval, and from interview dates where the child’s age was missing. Of 630 T4 interviews, 417 (all 37 Tamil-speaking, 211 refugee/conflict-affected and 169 Australian-born) took place between 15 March 2020 and 31 December 2021.'))
# S2 full prevalence
P = R['prev']
def cell(v, w, g):
    r = P.get(f'{v}|{w}', {}).get(g)
    return '' if not r else f"{r['k']}/{r['n']} ({r['pct']:.1f}; {r['lo']:.1f}{D}{r['hi']:.1f})"
def pt(v, w):
    t = P.get(f'{v}|{w}', {}).get('test')
    if not t: return ''
    s = pv(t['p'])
    if t.get('p_mc') is not None: s += f" [{pv(t['p_mc'])}]"
    return s
rows = []; bold = []
for v, lab in [('ipv', 'Any IPV, current or most recent partner'), ('psy', 'Psychological IPV'), ('ctrl', 'Controlling behaviours'), ('acts', 'Humiliation, threats or physical acts'), ('phy', 'Physical IPV'),
               ('mde', 'Current MDE (MINI)'), ('core', 'Core depressive symptoms (screen)'), ('ptsd_full', 'Current PTSD (full MINI algorithm)'), ('ptsd_sx', 'PTSD symptom criteria A to D'), ('hitr', 'High cumulative trauma, as reported at each administration (3 or more of 19 events)')]:
    bold.append(len(rows)); rows.append([lab, '', '', '', ''])
    for w in W:
        if f'{v}|{w}' in P:
            rows.append([w] + [cell(v, w, g) for g in G] + [pt(v, w)])
T.append(dict(title='Supplementary Table S2. Prevalence of IPV, depression, PTSD and trauma by wave and group, n/N (%; Wilson 95% CI).', header=['Measure and wave'] + [LAB[g] for g in G] + ['p'], rows=rows, bold=bold,
              note='p values from chi-square tests across groups; Monte Carlo permutation p values (5,000 permutations) in brackets where an expected count was below five. The woman’s own trauma inventory was administered at T1, T4, T5 and T6 only; responses were not consistent across administrations, so analyses use the baseline count.'))
# S3 Sri Lanka vs India
S = R['srilanka_india']; b = R['srilanka_india_base']
rows = []; bold = []
bold.append(len(rows)); rows.append(['Baseline characteristics', '', ''])
rows.append(['Women, n', str(b['Sri Lanka']['n']), str(b['India']['n'])])
rows.append(['Age, mean', f"{b['Sri Lanka']['age']:.1f}", f"{b['India']['age']:.1f}"])
rows.append(['Years in Australia, mean', f"{b['Sri Lanka']['yrs_aus']:.1f}", f"{b['India']['yrs_aus']:.1f}"])
rows.append(['Ever fled home as a refugee', f"{b['Sri Lanka']['flight']}", f"{b['India']['flight']}"])
rows.append(['Ever an unarmed civilian in a war zone', f"{b['Sri Lanka']['war']}", f"{b['India']['war']}"])
rows.append(['High cumulative trauma', f"{b['Sri Lanka']['hitr']}", f"{b['India']['hitr']}"])
rs = {1: 'citizen', 2: 'permanent resident', 4: 'bridging visa', 5: 'asylum applicant', 8: 'other'}
rows.append(['Residence status', '; '.join(f"{rs[int(float(k))]} {v}" for k, v in sorted(b['Sri Lanka']['rstat'].items(), key=lambda x: float(x[0]))), '; '.join(f"{rs[int(float(k))]} {v}" for k, v in sorted(b['India']['rstat'].items(), key=lambda x: float(x[0])))])
for v, lab in [('ipv', 'Any IPV'), ('mde', 'Current MDE'), ('core', 'Core depressive symptoms'), ('ptsd_full', 'Current PTSD (full MINI algorithm)'), ('ptsd_sx', 'PTSD symptom criteria A to D')]:
    bold.append(len(rows)); rows.append([lab + ', n/N by wave', '', ''])
    for w in W:
        rows.append([w, S[f'{v}|{w}|Sri Lanka'], S[f'{v}|{w}|India']])
T.append(dict(title='Supplementary Table S3. Tamil-speaking women by country of birth: baseline characteristics and outcomes by wave.', header=['', 'Born in Sri Lanka', 'Born in India'], rows=rows, bold=bold,
              note='Counts are small; percentages are not shown because denominators fall below 10 for India-born women from T3 onwards.'))
# S4 trauma items
d1 = fr['T1'].merge(L[L.wave == 'T1'][['ID', 'group']].rename(columns={'ID': 'STUDYID'}), on='STUDYID')
items = [f'8_{i}TRMY' for i in range(1, 20)]
X = d1[items].apply(pd.to_numeric, errors='coerce').where(lambda x: x.isin([0, 1]))
war = X[['8_1TRMY', '8_2TRMY', '8_17TRMY']].sum(axis=1, min_count=1)
tot = X.sum(axis=1, min_count=15)
d1['tot'] = tot; d1['non'] = tot - war
rows = [[k] + [v[g] for g in G] for k, v in R['trauma_items_T1'].items()]
rows.append(['Total count of 19 events, mean (SD)'] + [f"{d1[d1.group == g].tot.mean():.2f} ({d1[d1.group == g].tot.std():.2f})" for g in G])
rows.append(['Count of 16 events excluding items 1, 2 and 17, mean (SD)'] + [f"{d1[d1.group == g].non.mean():.2f} ({d1[d1.group == g].non.std():.2f})" for g in G])
T.append(dict(title='Supplementary Table S4. Lifetime potentially traumatic events reported at baseline by group, n/N (%).', header=['Event'] + [LAB[g] for g in G], rows=rows,
              note='Items 1, 2 and 17 are war-related. Items 10, 18 and 19 could capture IPV and were excluded in sensitivity analyses of trauma adjustment. Partner unemployment, recorded in the same section of the questionnaire at later waves, is not a traumatic event and was not counted.'))
# S5 trauma adjustment
ta = R['trauma_adjust_mde']
rows = [['No trauma term (same sample)', ci(ta['base']), '', '']]
for k, lab in [('hitr_t1', 'High cumulative trauma (3 or more of 19)'), ('trc_t1', 'Trauma count (19 items, per event)'), ('hitr_noipv_t1', 'High cumulative trauma excluding items 10, 18, 19'), ('trc_noipv_t1', 'Trauma count excluding items 10, 18, 19 (per event)')]:
    v = ta[k]; rows.append([lab, ci(v['ipv']), ci(v['trauma']), f"{v['atten_pct']:.1f}"])
T.append(dict(title='Supplementary Table S5. Lagged association of IPV with current MDE, with and without adjustment for baseline trauma (same analytic sample).', header=['Trauma term added', 'IPV OR (95% CI)', 'Trauma OR (95% CI)', 'Change in IPV log OR, %'], rows=rows,
              note=f"All models adjust for MDE at the previous wave and group; {ta['n_obs']:,} observations from {ta['n_id']} women, {ta['events']} events; Mancl–DeRouen standard errors. Because odds ratios are not collapsible, changes between nested models are approximate."))
# S6 adjusted coefficients
names = {'ipv_lag': 'IPV at previous wave', 'mde_lag': 'MDE at previous wave', 'ptsd_full_lag': 'PTSD at previous wave', 'C(g)[T.Conflict]': 'Group: refugee/conflict-affected (vs Australian-born)', 'C(g)[T.Tamil]': 'Group: Tamil-speaking (vs Australian-born)',
         'C(wave_f)[T.T3]': 'Wave T3 (vs T2)', 'C(wave_f)[T.T4]': 'Wave T4 (vs T2)', 'C(wave_f)[T.T5]': 'Wave T5 (vs T2)', 'C(wave_f)[T.T6]': 'Wave T6 (vs T2)', 'lag_len': 'Years since previous interview', 'age': 'Age at baseline (per year)',
         'postschool': 'Post-school qualification', 'govinc': 'Government benefits main income', 'partnered': 'Partnered at outcome wave', 'preg': 'Pregnant at outcome wave', 'trc_t1': 'Baseline trauma count (per event)'}
am, ap = R['adjusted_mde'], R['adjusted_ptsd_full']
rows = []
for k in ['ipv_lag', 'mde_lag', 'ptsd_full_lag', 'C(g)[T.Tamil]', 'C(g)[T.Conflict]', 'C(wave_f)[T.T3]', 'C(wave_f)[T.T4]', 'C(wave_f)[T.T5]', 'C(wave_f)[T.T6]', 'lag_len', 'age', 'postschool', 'govinc', 'partnered', 'preg', 'trc_t1']:
    a = am['covars'].get(k); p = ap['covars'].get(k)
    if k == 'mde_lag': p = None
    if k == 'ptsd_full_lag': a = None
    rows.append([names[k], ci(a) if a else '', pv(a['p']) if a else '', ci(p) if p else '', pv(p['p']) if p else ''])
rows.append(['IPV at previous wave, model adding COVID-19 period', ci(am['ipv_plus_covid']), pv(am['ipv_plus_covid']['p']), ci(ap['ipv_plus_covid']), pv(ap['ipv_plus_covid']['p'])])
rows.append(['COVID-19 period interview', ci(am['covid']), pv(am['covid']['p']), ci(ap['covid']), pv(ap['covid']['p'])])
rows.append(['IPV at previous wave, unadjusted model in same sample', ci(am['ipv_min_same_sample']), '', ci(ap['ipv_min_same_sample']), ''])
rows.append(['IPV × group interaction in adjusted model, p', '', pv(am['interaction']['p']), '', pv(ap['interaction']['p'])])
T.append(dict(title='Supplementary Table S6. Adjusted lagged models for current MDE and current PTSD (full MINI algorithm).', header=['Term', 'MDE: OR (95% CI)', 'p', 'PTSD: OR (95% CI)', 'p'], rows=rows,
              note=f"MDE model: {am['n_obs']:,} observations, {am['n_id']} women, {am['events']} events. PTSD model: {ap['n_obs']:,} observations, {ap['n_id']} women, {ap['events']} events; with so few PTSD events the adjusted PTSD model is unstable and is shown for completeness. GEE logit, exchangeable correlation, Mancl–DeRouen standard errors."))
# S7 sensitivity for lagged models
def hrow(lab, m, p, mi=None, n=None):
    return [lab, ci(m['ipv']), str(m.get('events', '')), ci(p['ipv']), str(p.get('events', '')), pv(mi) if mi is not None else '']
rows = [hrow('Primary analysis', R['primary_mde'], R['primary_ptsd_full'], R['primary_mde']['interaction']['p'])]
rows.append(['Conventional robust standard errors', ci(R['primary_mde']['ipv_robust']), str(R['primary_mde']['events']), ci(R['primary_ptsd_full']['ipv_robust']), str(R['primary_ptsd_full']['events']), ''])
for k, lab in [('sens_srilanka_only', 'Tamil-speaking group restricted to Sri Lankan-born women'), ('sens_exclude_gulf', 'Excluding women born in Kuwait, Saudi Arabia, Jordan, Egypt and Morocco'),
               ('sens_conflict_by_exposure', 'Refugee/conflict-affected group restricted to women with individual conflict exposure'), ('sens_consecutive_waves', 'Consecutive-wave pairs only'), ('sens_partnered_only', 'Partnered at outcome wave only')]:
    s = R[k]; rows.append(hrow(lab, s['H_mde'], s['H_ptsd_full'], s['H_mde']['interaction']['p']))
rows.append(['Inverse-probability-of-retention weighted', ci(R['ipw']['mde']['ipv']), '', ci(R['ipw']['ptsd_full']['ipv']), '', ''])
rows.append(['Adjusted model (Supplementary Table S6)', ci(am['ipv']), str(am['events']), ci(ap['ipv']), str(ap['events']), pv(am['interaction']['p'])])
rows.append(['Adjusted model plus COVID-19 period', ci(am['ipv_plus_covid']), '', ci(ap['ipv_plus_covid']), '', ''])
C = R['h1_components']
for c, lab in [('ctrl', 'Exposure: controlling behaviours'), ('acts', 'Exposure: humiliation, threats or physical acts'), ('phy', 'Exposure: physical IPV')]:
    rows.append([lab, ci(C[f'{c}_mde']['ipv']), str(C[f'{c}_mde']['events']), ci(C[f'{c}_ptsd_full']['ipv']), str(C[f'{c}_ptsd_full']['events']), ''])
rows.append(['Outcomes: core depressive symptoms / PTSD symptom criteria A to D', ci(R['primary_core']['ipv']), str(R['primary_core']['events']), ci(R['primary_ptsd_sx']['ipv']), str(R['primary_ptsd_sx']['events']), pv(R['primary_core']['interaction']['p'])])
ac, asx = R['adjusted_core'], R['adjusted_ptsd_sx']
rows.append(['Adjusted model, core depressive symptoms / PTSD symptom criteria', ci(ac['ipv']), str(ac['events']), ci(asx['ipv']), str(asx['events']), ''])
T.append(dict(title='Supplementary Table S7. Sensitivity analyses for the lagged association of IPV with current MDE and current PTSD.', header=['Analysis', 'MDE: OR (95% CI)', 'Events', 'PTSD: OR (95% CI)', 'Events', 'IPV × group p (MDE)'], rows=rows,
              note=f"All models adjust for the outcome at the previous wave and group. The IPV × group interaction for PTSD symptom criteria was p = {pv(R['primary_ptsd_sx']['interaction']['p'])}. Weighted models use independence working correlation and robust standard errors; all others use exchangeable correlation and Mancl–DeRouen standard errors. These analyses are secondary and are not corrected for multiple testing."))
# S8 trajectory sensitivity
rows = []
def tr(lab, gxt, sl):
    return [lab] + sum([[ci(sl[o]) if sl.get(o) and 'OR' in sl[o] else '', pv(gxt[o]['p']) if gxt.get(o) and 'p' in gxt[o] else ''] for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']], [])
main_g = {o: R[f'traj_{o}']['gxt_linear'] for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}
main_s = {o: R[f'traj_{o}']['slope_Tamil'] for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}
rows.append(tr('Primary analysis', main_g, main_s))
for k, lab in [('sens_srilanka_only', 'Sri Lankan-born Tamil-speaking women only'), ('sens_exclude_gulf', 'Excluding women born in Kuwait, Saudi Arabia, Jordan, Egypt and Morocco'), ('sens_conflict_by_exposure', 'Conflict group restricted to individual conflict exposure'),
               ('sens_consecutive_waves', 'Consecutive-wave pairs only'), ('sens_partnered_only', 'Partnered observations only')]:
    s = R[k]
    rows.append(tr(lab, {o: s[f'traj_{o}']['gxt'] for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}, {o: s[f'traj_{o}']['tamil_slope'] for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}))
ip = R['ipw']
rows.append(tr('Inverse-probability-of-retention weighted', {o: ip.get(f'traj_{o}', {}).get('gxt', {}) for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}, {o: ip.get(f'traj_{o}', {}).get('tamil_slope', {}) for o in ['ipv', 'mde', 'ptsd_full', 'ptsd_sx']}))
T.append(dict(title='Supplementary Table S8. Sensitivity analyses for trajectories: odds ratio per year among Tamil-speaking women and group × time interaction p.', header=['Analysis', 'Any IPV: Tamil OR/year', 'p (group × time)', 'MDE: Tamil OR/year', 'p', 'PTSD (full): Tamil OR/year', 'p', 'PTSD criteria A–D: Tamil OR/year', 'p'], rows=rows,
              note='Time in years since baseline. The consecutive-wave and partnered restrictions affect the trajectory data only through the observations retained. Weighted models were not fitted for PTSD by the full algorithm.'))
# S9 attrition
A = R['attrition_T5']; rows = []
labs = {'ipv': 'Any IPV', 'mde': 'Current MDE', 'core': 'Core depressive symptoms', 'ptsd_sx': 'PTSD symptom criteria A to D', 'hitr_t1': 'High cumulative trauma', 'partnered_t1': 'Married or de facto', 'postschool': 'Post-school qualification', 'govinc': 'Government benefits main income'}
for g in G:
    rows.append([f"{LAB[g]} (retained {A[g]['n_ret']} of {A[g]['n']})", '', '', ''])
    for k, lab in labs.items():
        v = A[g][k]; rows.append([lab, v['ret'], v['lost'], pv(v['p'])])
    v = A[g]['age']; rows.append(['Age, mean', f"{v['ret']:.1f}", f"{v['lost']:.1f}", pv(v['p'])])
bold = [i for i, r in enumerate(rows) if r[1] == '']
T.append(dict(title='Supplementary Table S9. Baseline characteristics of women retained at T5 and women lost to follow-up, by group.', header=['Baseline characteristic', 'Retained, n/N', 'Lost, n/N', 'p'], rows=rows, bold=bold,
              note='Fisher’s exact test for proportions and t test for age.'))
# S10 within-person
wp = R['within_person_tamil']
rows = [['Any IPV', f"{wp['ipv_T1T5']['t1']} → {wp['ipv_T1T5']['t5']}", f"{wp['ipv_T1T6']['t1']} → {wp['ipv_T1T6']['t6']}"],
        ['Current MDE', f"{wp['mde_T1T5']['t1']} → {wp['mde_T1T5']['t5']}", f"{wp['mde_T1T6']['t1']} → {wp['mde_T1T6']['t6']}"],
        ['Current PTSD (full MINI algorithm)', f"{wp['ptsd_full_T1T5']['t1']} → {wp['ptsd_full_T1T5']['t5']}", f"{wp['ptsd_full_T1T6']['t1']} → {wp['ptsd_full_T1T6']['t6']}"],
        ['PTSD symptom criteria A to D', f"{wp['ptsd_sx_T1T5']['t1']} → {wp['ptsd_sx_T1T5']['t5']}", f"{wp['ptsd_sx_T1T6']['t1']} → {wp['ptsd_sx_T1T6']['t6']}"]]
rows.append(['', '', ''])
rows.append([f"Women completing every wave T1 to T5 (n = {wp['completers_T1_T5_n']}): any IPV, T1 to T5", ', '.join(wp['completers_ipv_by_wave'][w].split('/')[0] for w in W[:5]), ''])
rows.append(['Same women: current MDE, T1 to T5', ', '.join(wp['completers_mde_by_wave'][w].split('/')[0] for w in W[:5]), ''])
rows.append(['Same women: PTSD symptom criteria, T1 to T5', ', '.join(wp['completers_ptsdsx_by_wave'][w].split('/')[0] for w in W[:5]), ''])
rows.append([f"Women reporting IPV at T5 (n = {wp['ipv_T5_cases']}): born in Sri Lanka", str(wp['ipv_T5_cases_srilanka']), ''])
rows.append(['Women reporting IPV at T5: no IPV reported at any earlier wave', str(wp['ipv_T5_none_earlier']), ''])
T.append(dict(title='Supplementary Table S10. Within-person change among Tamil-speaking women.', header=['Outcome', f"Women seen at T1 and T5 (n = {wp['ipv_T1T5']['n']}): number at T1 → T5", f"Women seen at T1 and T6 (n = {wp['ipv_T1T6']['n']}): number at T1 → T6"], rows=rows,
              note='Numbers of women with each outcome among those observed at both waves.'))
json.dump(T, open('tables.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(len(T), 'tables'); print(T[3]['rows'][-2:]); print(T[6]['rows'][:3])
