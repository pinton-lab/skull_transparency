#!/usr/bin/env python3
"""Report Fig. 3 (lens phases + pressure at the 38 design points, full wave and predicted) and the metric
panels for Figs. 4 and 5, in the manuscript dark style."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
plt.rcParams.update({'font.size': 9, 'axes.facecolor': 'black', 'figure.facecolor': 'black', 'axes.edgecolor': '0.5',
                     'axes.labelcolor': 'w', 'xtick.color': '0.8', 'ytick.color': '0.8', 'text.color': 'w',
                     'axes.spines.top': False, 'axes.spines.right': False})
COL = {'A': '#ff73bf', 'B': '#f2a600', 'C1': '#9aa4b1', 'Ceq': '#9887ef', 'C': '#33ddff', 'C_shift2mm': '#00b894', 'C_tilt5deg': '#ec4647'}
LBL = {'A': 'A nearest window, single focus', 'B': 'B optimized pose, single focus', 'C1': 'C pose, single focus',
       'Ceq': 'C pose, equal-pressure lens', 'C': 'C joint pose and lens', 'C_shift2mm': 'C moved 2 mm', 'C_tilt5deg': 'C tilted 5°'}
L = np.load(R + '/data/lens.npz'); HC = np.load(R + '/data/H_C.npz'); M = json.load(open(R + '/data/metrics.json'))
el, apex, aim = HC['elem'], HC['apex'], HC['aim']
u = np.cross(aim, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(aim, u); x, y = (el - apex) @ u, (el - apex) @ w
fig = plt.figure(figsize=(12.6, 3.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.12, left=0.02, right=0.98, bottom=0.17, top=0.88)
for i, (key, ttl) in enumerate((('phiC1', 'single-focus lens'), ('phiC', 'joint lens, 38 points'))):
    ax = fig.add_subplot(gs[i]); sc = ax.scatter(x, y, c=np.mod(L[key], 2 * np.pi), s=5, cmap='twilight', vmin=0, vmax=2 * np.pi, lw=0)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(ttl, color='w', fontsize=10.5)
    ax.plot([-25, -5], [-37, -37], color='w', lw=2); ax.text(-15, -41, '20 mm', ha='center', va='top', fontsize=8)
cax = fig.add_axes([0.272, 0.25, 0.008, 0.5]); cb = fig.colorbar(sc, cax=cax, ticks=[0, np.pi, 2 * np.pi])
cb.ax.set_yticklabels(['0', 'π', '2π']); cb.set_label('lens phase (rad)', color='w'); cb.outline.set_edgecolor('w')
ax = fig.add_subplot(gs[2]); o = np.argsort(np.array(M['C1']['p_points_Pa']))
sc0 = np.array(M['C1']['p_points_Pa'])[0] / L['pred_C_single'][0]
for key, pk in (('C1', 'pred_C_single'), ('Ceq', 'pred_C_equal'), ('C', 'pred_C_multi')):
    v = np.array(M[key]['p_points_Pa'])[o]
    ax.plot(np.arange(len(v)), v, '-o', color=COL[key], ms=3.5, lw=1.2, label=LBL[key])
    ax.plot(np.arange(len(v)), (L[pk] * sc0)[o], '_', color=COL[key], ms=6, alpha=0.8)
ax.set_xlabel('design point (sorted by single-focus pressure)'); ax.set_ylabel('peak pressure (Pa per 1 Pa element drive)')
ax.set_xlim(-1, len(o)); ax.grid(axis='y', color='0.25', lw=0.6); ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.text(0.99, 0.02, 'dots: full wave   ticks: reciprocity prediction', transform=ax.transAxes, ha='right', fontsize=7.5, color='0.7')
fig.savefig(R + '/figs_ms/fig3_lens.png', dpi=170); fig.savefig(R + '/figs_ms/fig3_lens.pdf')
def panels(cases, out):
    K = [('tumour_cov_6dB', 'target within 6 dB\nof the brain peak', 100, '%'), ('p_points_min_Pa', 'weakest design point', 1, 'Pa'),
         ('tumour_mean_Pa', 'mean target pressure', 1, 'Pa'), ('peak_brain_Pa', 'brain peak (≥ 5 mm from bone)', 1, 'Pa')]
    fig, axs = plt.subplots(1, 4, figsize=(12.6, 2.6)); fig.subplots_adjust(left=0.05, right=0.99, bottom=0.12, top=0.8, wspace=0.35)
    for ax, (k, ttl, sc, un) in zip(axs, K):
        v = [M[c][k] * sc for c in cases]
        ax.bar(range(len(cases)), v, color=[COL[c] for c in cases], width=0.72)
        for i, vi in enumerate(v): ax.text(i, vi * 1.02, f'{vi:.0f}{un}' if un == '%' else f'{vi:.2f}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks([]); ax.set_title(ttl, fontsize=9.5); ax.set_ylim(0, max(v) * 1.22); ax.grid(axis='y', color='0.25', lw=0.6)
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in cases]
    fig.legend(h, [LBL[c] for c in cases], loc='lower center', ncol=len(cases), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(out, dpi=170, bbox_inches='tight')
panels(['A', 'B', 'Ceq', 'C'], R + '/figs_ms/fig4b_metrics.png')
panels(['C', 'C_shift2mm', 'C_tilt5deg'], R + '/figs_ms/fig5b_metrics.png')
print('ok')
