#!/usr/bin/env python3
"""Report figure: the target (pons + both middle cerebellar peduncles) and the 38 lens design points
on the MNI152 T1, manuscript dark style."""
import json, numpy as np, nibabel as nib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates, binary_dilation, binary_erosion
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
T1 = '/celerina/gfp/mfs/neuromod_parameters/templates/mni152_icbm_2009a/mni_icbm152_t1_tal_nlin_sym_09a.nii'
SH = np.load(R + '/data/shape_mni.npy'); P = np.array(json.load(open(R + '/data/targets.json'))['mni'])
t1 = nib.load(T1); inv = np.linalg.inv(t1.affine); dat = t1.get_fdata()
C0 = np.rint(SH.mean(0)); HW, STEP = 38.0, 0.25; n = int(2 * HW / STEP) + 1; u = np.linspace(-HW, HW, n)
PL = ((2, 'axial z = %d mm', 'right → left (mm)', 'posterior → anterior (mm)', 0, 1),
      (1, 'coronal y = %d mm', 'right → left (mm)', 'inferior → superior (mm)', 0, 2),
      (0, 'sagittal x = %d mm', 'posterior → anterior (mm)', 'inferior → superior (mm)', 1, 2))
cuts = {2: C0[2], 1: -38.0, 0: 14.0}
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.7), facecolor='black')
for a, (axis, ttl, xl, yl, dA, dB) in zip(axs, PL):
    cen = C0.copy(); cen[axis] = cuts[axis]
    A_, B_ = np.meshgrid(u, u, indexing='ij'); pp = np.zeros((A_.size, 3))
    pp[:, dA] = A_.ravel() + cen[dA]; pp[:, dB] = B_.ravel() + cen[dB]; pp[:, axis] = cen[axis]
    bg = map_coordinates(dat, (inv @ np.c_[pp, np.ones(len(pp))].T)[:3], order=1).reshape(n, n)
    ext = [-HW + cen[dA], HW + cen[dA], -HW + cen[dB], HW + cen[dB]]
    a.imshow(bg.T, cmap='gray', origin='lower', extent=ext)
    sl = SH[np.abs(SH[:, axis] - cen[axis]) <= 0.5]
    m = np.zeros((n, n)); ia = np.clip(np.rint((sl[:, dA] - cen[dA] + HW) / STEP).astype(int), 0, n - 1)
    ib = np.clip(np.rint((sl[:, dB] - cen[dB] + HW) / STEP).astype(int), 0, n - 1); m[ia, ib] = 1
    m = binary_erosion(binary_dilation(m, iterations=6), iterations=3).astype(float)   # close the 1 mm lattice
    a.imshow(np.where(m.T > 0, 1.0, np.nan), cmap='autumn', origin='lower', extent=ext, alpha=0.28, vmin=0, vmax=1)
    a.contour(u + cen[dA], u + cen[dB], m.T, levels=[0.5], colors='#ffb347', linewidths=1.1)
    pk = P[np.abs(P[:, axis] - cen[axis]) <= 4.5]
    a.plot(pk[:, dA], pk[:, dB], '+', color='cyan', ms=9, mew=1.6)
    if axis != 0: a.invert_xaxis()                      # radiological left on the right side
    a.set_title(ttl % cen[axis], color='w', fontsize=10.5); a.set_xlabel(xl, color='0.8', fontsize=8.5)
    a.set_ylabel(yl, color='0.8', fontsize=8.5); a.tick_params(colors='0.7', labelsize=7.5)
    for s in a.spines.values(): s.set_color('0.4')
fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.12, wspace=0.28)
for ext in ('png', 'pdf'):
    fig.savefig(R + f'/figs_ms/fig0_target.{ext}', dpi=170, facecolor='black')
print('design points', len(P), 'shape mL', len(SH) / 1000)
