import json, os, numpy as np, pandas as pd
os.makedirs('fig', exist_ok=True)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
L = pd.read_pickle('long.pkl'); R = json.load(open('results.json'))
G = ['Tamil', 'Conflict', 'Australian-born']
LAB = {'Tamil': 'Tamil-speaking', 'Conflict': 'Refugee/conflict-affected', 'Australian-born': 'Australian-born'}
COL = {'Tamil': '#f47230', 'Conflict': '#257de0', 'Australian-born': '#00b894'}
MK = {'Tamil': 'o', 'Conflict': 's', 'Australian-born': '^'}
W = ['T1', 'T2', 'T3', 'T4', 'T5', 'T6']
yrs = L.groupby('wave').t_years.median()
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#444444', 'ytick.color': '#444444'})
def wil(k, n):
    z = 1.959964; p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
panels = [('ipv', 'a  Any IPV, current or most recent partner'), ('mde', 'b  Current major depressive episode'),
          ('ptsd_full', 'c  Current PTSD, full MINI algorithm'), ('ptsd_sx', 'd  PTSD symptom criteria A to D')]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), dpi=300)
off = {'Tamil': -0.12, 'Conflict': 0.0, 'Australian-born': 0.12}
for ax, (v, title) in zip(axes.flat, panels):
    for g in G:
        xs, ps, los, his = [], [], [], []
        for i, w in enumerate(W):
            s = L[(L.wave == w) & (L.group == g)][v].dropna()
            if len(s) == 0: continue
            k = int((s == 1).sum()); n = len(s); lo, hi = wil(k, n)
            xs.append(i + off[g]); ps.append(k / n * 100); los.append(lo * 100); his.append(hi * 100)
        ps, los, his = np.array(ps), np.array(los), np.array(his)
        ax.errorbar(xs, ps, yerr=[ps - los, his - ps], color=COL[g], marker=MK[g], ms=4.5, lw=1.4, elinewidth=0.8,
                    capsize=0, mec='white', mew=0.6, label=LAB[g])
    ax.set_title(title, loc='left', fontsize=9, fontweight='bold', color='#191919')
    ax.set_xticks(range(6)); ax.set_xticklabels([f'{w}\n{yrs[w]:.1f} y' for w in W], fontsize=8)
    ax.set_ylabel('Prevalence, % (95% CI)')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
handles = [Line2D([0], [0], color=COL[g], marker=MK[g], lw=1.4, ms=5, mec='white', label=LAB[g]) for g in G]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig('fig/Figure1.png', dpi=300); fig.savefig('fig/Figure1.pdf')
print('fig1 ok')

# ---------------- Figure 2 forest
rows = []
for o, ttl in [('mde', 'Outcome: current MDE'), ('ptsd_full', 'Outcome: current PTSD')]:
    rows.append(('hdr', ttl, None, None))
    for g in G:
        s = R[f'strat_{o}_{g}']
        rows.append(('grp', LAB[g], s['ipv'], f"{s['ev_exposed']}/{s['n_exposed']} vs {s['ev_unexposed']}/{s['n_unexposed']}"))
    p = R[f'primary_{o}']
    rows.append(('pool', 'Pooled, adjusted for group', p['ipv'], f"{p['events']} events, {p['n_obs']:,} obs"))
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
y = len(rows)
yt, yl = [], []
for kind, lab, est, ev in rows:
    y -= 1
    if kind == 'hdr':
        ax.text(-0.02, y, lab, fontweight='bold', fontsize=8.5, va='center', ha='right', transform=ax.get_yaxis_transform())
        continue
    yt.append(y); yl.append(lab)
    col = '#555555' if kind == 'pool' else COL[[g for g in G if LAB[g] == lab][0]]
    if kind == 'pool':
        b, lo, hi = est['OR'], est['lo'], est['hi']
        ax.fill([lo, b, hi, b], [y, y + 0.28, y, y - 0.28], color='#555555')
    else:
        ax.plot([est['lo'], est['hi']], [y, y], color=col, lw=1.4)
        g = [g for g in G if LAB[g] == lab][0]
        ax.plot(est['OR'], y, marker=MK[g], color=col, ms=6, mec='white', mew=0.6)
    ax.text(1.03, y, f"{est['OR']:.2f} ({est['lo']:.2f}-{est['hi']:.2f})", transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.text(1.52, y, ev, transform=ax.get_yaxis_transform(), va='center', fontsize=8, color='#444444')
ax.axvline(1, color='#888888', lw=0.8, ls='--')
ax.set_xscale('log'); ax.set_xlim(0.2, 80)
ax.set_xticks([0.25, 1, 4, 16, 64]); ax.set_xticklabels(['0.25', '1', '4', '16', '64']); ax.minorticks_off()
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8.5)
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.set_xlabel('Odds ratio, IPV at previous wave (log scale)')
ax.text(1.03, len(rows) - 0.4, 'OR (95% CI)', transform=ax.get_yaxis_transform(), fontweight='bold', fontsize=8)
ax.text(1.52, len(rows) - 0.4, 'Events: exposed vs unexposed', transform=ax.get_yaxis_transform(), fontweight='bold', fontsize=8)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig.subplots_adjust(left=0.27, right=0.585, bottom=0.14, top=0.93)
fig.savefig('fig/Figure2.png', dpi=300); fig.savefig('fig/Figure2.pdf')
print('fig2 ok')
