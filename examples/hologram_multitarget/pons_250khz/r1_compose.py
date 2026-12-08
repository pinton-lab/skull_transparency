import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
z = np.load(R + '/figs_ms/r1_renders.npz'); imgs = z['imgs']
COLS = [[0.10,0.10,0.13],[0.42,0.18,0.30],[0.86,0.27,0.10],[1.0,0.66,0.10],[1.0,0.97,0.82]]
GLOW = LinearSegmentedColormap.from_list('glow', list(zip([0.0,0.20,0.48,0.74,1.0], COLS)))
def crop(im, thr=16):
    g = im.sum(2); ys, xs = np.where(g > thr); p = 10
    return im[max(0, ys.min() - p):ys.max() + p, max(0, xs.min() - p):xs.max() + p]
fig = plt.figure(figsize=(13.6, 4.3), facecolor='black')
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.03, left=0.01, right=0.9)
for i, (img, ttl) in enumerate(zip(imgs, ('left side, bowl C (cyan)', 'right side, bowl A (pink)'))):
    ax = fig.add_subplot(gs[0, i]); ax.imshow(crop(img)); ax.axis('off'); ax.set_title(ttl, color='w', fontsize=11, pad=5)
ax = fig.add_subplot(gs[0, 2]); ax.set_facecolor('black')
ax.imshow(z['mfield'].T, origin='lower', extent=[-180, 180, -90, 90], cmap=GLOW, norm=Normalize(float(z['clo']), 1.0),
          alpha=z['malpha'].T, interpolation='bilinear', aspect='equal')
for key, col, lab in (('lonC', 'cyan', 'C'), ('lonA', '#ff73bf', 'A')):
    lo, la = z[key]; ax.plot(lo, la, 'o', mfc='none', mec=col, mew=1.8, ms=13); ax.text(lo + 9, la + 6, lab, color=col, fontsize=11, fontweight='bold')
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-90, 0, 90])
ax.set_xticklabels(['post', 'R', 'ant', 'L', 'post'], color='w', fontsize=8); ax.set_yticklabels(['base', 'equ', 'vtx'], color='w', fontsize=8)
ax.tick_params(colors='w', length=2); [s.set_color('0.5') for s in ax.spines.values()]
ax.set_title('equirectangular cylindrical map', color='w', fontsize=11, pad=5)
cax = fig.add_axes([0.915, 0.18, 0.013, 0.64])
cb = mpl.colorbar.ColorbarBase(cax, cmap=GLOW, norm=Normalize(0, 1), ticks=[0, 0.5, 1])
cb.set_label('normalized transmitted amplitude, 250 kHz', color='w', fontsize=11, labelpad=10)
cax.tick_params(colors='w', labelsize=10); cb.outline.set_edgecolor('w')
fig.savefig(R + '/figs_ms/fig1_map_bowls_napari.png', dpi=155, facecolor='black', bbox_inches='tight', pad_inches=0.12)
print('wrote')
