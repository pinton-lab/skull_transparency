#!/usr/bin/env python3
"""Report Fig. 2 (placement objective over transducer directions) and Fig. 3 (lens design and focal
pressure at the seven pons points, predicted and full-wave)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
COL = {'A': '#257de0', 'B': '#f47230', 'C': '#00b894', 'eq': '#6a4ce2'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
P = json.load(open(R + '/data/poses.json')); S = np.load(R + '/data/pose_scan.npy')
T = json.load(open(R + '/data/targets.json'))
# ---- Fig 2 ----
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, sharey=True)
AZ, EL = np.meshgrid(np.arange(-180, 180, 10.0), np.arange(-60, 61, 10.0))
for ax, col, ttl, tag in zip(axs, (3, 4), ('Pons centre only', 'All 38 design points (harmonic)'), 'ab'):
    ax.scatter(AZ, EL, s=60, marker='s', color='#eeeeee', lw=0)
    v = 10 * np.log10(S[:, col] / S[:, col].max())
    sc = ax.scatter(S[:, 0], S[:, 1], c=v, s=60, marker='s', cmap='viridis', vmin=-10, vmax=0, lw=0)
    for k, mk in (('A', 'o'), ('B', 's'), ('C', 'D')):
        p = P[k]['pose']
        ax.plot(p['az_deg'], p['el_deg'], mk, ms=9 if k != 'C' else 6, mfc='none', mec=INK, mew=1.6)
        ax.annotate(k, (p['az_deg'], p['el_deg']), xytext=(8, 6 if k != 'C' else -12), textcoords='offset points',
                    fontsize=10, fontweight='bold', color=INK)
    ax.set_xlabel('Azimuth (deg, 0 = anterior, +90 = left)'); ax.set_xlim(-185, 185); ax.set_xticks(range(-180, 181, 60))
    ax.text(-0.01, 1.02, f'({tag}) {ttl}', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=INK)
axs[0].set_ylabel('Elevation (deg, + = superior)')
cb = fig.colorbar(sc, ax=axs, shrink=0.85, pad=0.01); cb.set_label('Phase-only objective (dB re. best)')
fig.savefig(R + '/figs_ms/fig2_landscape.png', dpi=200, bbox_inches='tight'); fig.savefig(R + '/figs_ms/fig2_landscape.pdf', bbox_inches='tight')
import os, sys
if not os.path.exists(R + '/data/lens.npz'): sys.exit(0)
# ---- Fig 3 ----
L = np.load(R + '/data/lens.npz'); HC = np.load(R + '/data/H_C.npz'); M = json.load(open(R + '/data/metrics.json'))
el, apex, aim = HC['elem'], HC['apex'], HC['aim']
u = np.cross(aim, [0, 0, 1.0]); u /= np.linalg.norm(u); w = np.cross(aim, u)
x, y = (el - apex) @ u, (el - apex) @ w
fig = plt.figure(figsize=(10.5, 3.5), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
for i, (key, ttl) in enumerate((('phiC1', 'Single-focus lens'), ('phiC', 'Joint lens (seven points)'))):
    ax = fig.add_subplot(gs[i])
    sc = ax.scatter(x, y, c=np.mod(L[key], 2 * np.pi), s=5, cmap='twilight', vmin=0, vmax=2 * np.pi, lw=0)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.text(0.0, 1.02, f'({"ab"[i]}) {ttl}', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=INK)
    ax.plot([-25, -5], [-36, -36], color=INK, lw=2); ax.text(-15, -40, '20 mm', ha='center', va='top', fontsize=8, color=INK)
cb = fig.colorbar(sc, ax=fig.axes[:2], shrink=0.7, pad=0.01, ticks=[0, np.pi, 2 * np.pi])
cb.ax.set_yticklabels(['0', 'π', '2π']); cb.set_label('Lens phase (rad)')
ax = fig.add_subplot(gs[2]); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
names = T['names']; xx = np.arange(7); bw = 0.26
pC1 = np.array(M['C1']['p_points_Pa']); pC = np.array(M['C']['p_points_Pa']); pEq = np.array(M['Ceq']['p_points_Pa'])
for j, (v, lab, cc) in enumerate(((pC1, 'single focus', COL['B']), (pEq, 'equal-pressure lens', COL['eq']),
                                   (pC, 'joint lens (balanced)', COL['C']))):
    ax.bar(xx + (j - 1) * (bw + 0.02), v, bw, color=cc, label=lab)
sp = L['pred_C_single'] / L['pred_C_single'][0] * pC1[0]
ax.plot(xx - (bw + 0.02), sp, '_', color=INK, ms=9, mew=1.6, label='predicted (reciprocity)')
ax.plot(xx + (bw + 0.02), L['pred_C_multi'] / L['pred_C_single'][0] * pC1[0], '_', color=INK, ms=9, mew=1.6)
ax.plot(xx, L['pred_C_equal'] / L['pred_C_single'][0] * pC1[0], '_', color=INK, ms=9, mew=1.6)
ax.set_xticks(xx, names, rotation=30); ax.set_ylabel('Focal pressure (Pa per 1 Pa element drive)')
ax.legend(frameon=False, fontsize=7.5, loc='upper right')
ax.text(-0.01, 1.02, '(c) Pressure at the seven points, full wave', transform=ax.transAxes, fontsize=9.5, fontweight='bold', color=INK)
fig.savefig(R + '/figs_ms/fig3_lens.png', dpi=200, bbox_inches='tight'); fig.savefig(R + '/figs_ms/fig3_lens.pdf', bbox_inches='tight')
