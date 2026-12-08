#!/usr/bin/env python3
"""Report Figs. 4 and 5 in the manuscript targeting style (compose_targeting_mni_v2.py): 250 kHz peak
pressure overlaid on the MNI152 ICBM 2009a T1, rows = cases, cols = sagittal / coronal / axial through
the centre pons point, +-2 mm through-plane MIP, hot overlay normalized to each case's brain peak
(Fig. 4) or to case C's brain peak (Fig. 5), -6 dB cyan / -3 dB white contours, dashed 8 mm tumour
model, cyan + = the seven target points within the slab."""
import json, sys, numpy as np, nibabel as nib, matplotlib
matplotlib.use('Agg'); import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import map_coordinates
sys.path.insert(0, '/celerina/gfp/mfs/tuba/src'); from tuba.species import human
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
T1 = '/celerina/gfp/mfs/neuromod_parameters/templates/mni152_icbm_2009a/mni_icbm152_t1_tal_nlin_sym_09a.nii'
MEDD = '/celerina/gfp/mfs/fullwave2_transcranial_aperturegrowth/halle_hemis_tr_6ppw'
CLO = np.array(json.load(open(MEDD + '/meta.json'))['crop_lo_ds'], float)
T = json.load(open(R + '/data/targets.json')); PAD = T['pad']; MNIs = np.array(T['mni'])
SH = np.load(R + '/data/shape_mni.npy'); C0 = np.rint(SH.mean(0))          # panels centred on the shape
M = json.load(open(R + '/data/metrics.json')); rec = np.load(R + '/data/recorders_inward.npy')
shp = np.load(R + '/data/c_1mm.npy', mmap_mode='r').shape
def mni2c(m):
    ras = human.mni_ras_to_halle_ras(np.atleast_2d(np.asarray(m, float)))
    return ((np.asarray(human.halle_ras_to_nrrd_voxel_mm(ras)) / 0.125 / 2) - CLO - 1.5) / 4 + PAD
t1 = nib.load(T1); inv = np.linalg.inv(t1.affine); data = t1.get_fdata()
hot = LinearSegmentedColormap.from_list('h', [(0, (0, 0, 0, 0)), (0.05, (0.5, 0, 0, .30)), (0.25, (0.9, 0.1, 0, .70)),
                                              (0.5, (1, .55, 0, .90)), (0.8, (1, .9, .2, .97)), (1, (1, 1, .85, 1))])
HW, STEP, MIP, NMIP = 34.0, 0.4, 2.0, 3
PLANES = [(0, 'sagittal x=%d', 'post → ANT (mm)', 'inf → SUP (mm)', 1, 2),
          (1, 'coronal y=%d', 'L → R (mm)', 'inf → SUP (mm)', 0, 2),
          (2, 'axial z=%d', 'L → R (mm)', 'post → ANT (mm)', 0, 1)]
n = int(round(2 * HW / STEP)) + 1; ax1d = np.linspace(-HW, HW, n)
def vol(name):
    p = np.load(R + f'/data/inward_{name}.npz')['pmax']; V = np.zeros(shp, np.float32); V[tuple(rec.T)] = p; return V
LBL = {'A': 'A  nearest window, single focus', 'B': 'B  optimized pose, single focus', 'C': 'C  joint pose and lens',
       'C_shift2mm': 'C moved 2 mm', 'C_tilt5deg': 'C tilted 5°'}
def figure(cases, refkey, out, cblabel):
    fig, axs = plt.subplots(len(cases), 3, figsize=(12.6, 4.05 * len(cases)), facecolor='black')
    for ri, cs in enumerate(cases):
        V = vol(cs); ref = M[cs if refkey is None else refkey]['peak_brain_Pa']
        for ci, (axis, tf, xl, yl, dA, dB) in enumerate(PLANES):
            a = axs[ri, ci]; ga, gb = np.meshgrid(ax1d, ax1d, indexing='ij')
            ovr = np.full((n, n), -np.inf); bg = None
            for mp in np.linspace(-MIP, MIP, 2 * NMIP + 1):
                pts = np.empty((ga.size, 3)); pts[:, dA] = ga.ravel() + C0[dA]; pts[:, dB] = gb.ravel() + C0[dB]; pts[:, axis] = C0[axis] + mp
                ovr = np.maximum(ovr, map_coordinates(V, mni2c(pts).T, order=1, mode='constant').reshape(n, n))
                if abs(mp) < 1e-9:
                    bg = map_coordinates(data, (inv @ np.c_[pts, np.ones(len(pts))].T)[:3], order=1).reshape(n, n)
            ov = np.clip(ovr / ref, 0, 1) ** 2; ext = [-HW, HW, -HW, HW]
            a.imshow(bg.T, cmap='gray', origin='lower', extent=ext, aspect='equal')
            a.imshow(ov.T, cmap=hot, origin='lower', extent=ext, aspect='equal', vmin=0, vmax=1)
            a.contour(ax1d, ax1d, ov.T, levels=[0.25, 0.5], colors=['#33ddff', '#ffffff'], linewidths=[0.9, 0.9], alpha=0.95)
            sl = SH[np.abs(SH[:, axis] - C0[axis]) <= 0.5]
            if len(sl):
                msk = np.zeros((n, n)); ia = np.clip(np.rint((sl[:, dA] - C0[dA] + HW) / STEP).astype(int), 0, n - 1)
                ib = np.clip(np.rint((sl[:, dB] - C0[dB] + HW) / STEP).astype(int), 0, n - 1); msk[ia, ib] = 1
                from scipy.ndimage import binary_dilation; msk = binary_dilation(msk, iterations=2).astype(float)
                a.contour(ax1d, ax1d, msk.T, levels=[0.5], colors='w', linewidths=0.8, linestyles='dashed', alpha=0.85)
            for m in MNIs:
                if abs(m[axis] - C0[axis]) <= 4.0:
                    a.plot(m[dA] - C0[dA], m[dB] - C0[dB], '+', color='cyan', ms=6, mew=1.2)
            a.set_title(tf % round(C0[axis]), color='w', fontsize=9.5, pad=3)
            a.set_xlabel(xl, color='0.8', fontsize=8); a.tick_params(colors='0.8', labelsize=7)
            if ci == 0:
                m = M[cs]
                a.set_ylabel(f"{LBL[cs]}\n{100*m['tumour_cov_6dB']:.0f}% of target within 6 dB", color='w', fontsize=10.5)
    cax = fig.add_axes([0.93, 0.13, 0.013, 0.74])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=hot, norm=mpl.colors.Normalize(0, 1)); cb.set_label(cblabel, color='w', fontsize=10)
    cax.tick_params(colors='w'); cb.outline.set_edgecolor('w')
    fig.subplots_adjust(left=0.085, right=0.915, top=0.96, bottom=0.05, wspace=0.05, hspace=0.2)
    fig.savefig(out, dpi=155, facecolor='black'); print('wrote', out)
figure(['A', 'B', 'C'], None, R + '/figs_ms/fig4_focus_atlas.png', 'peak intensity / brain peak of the same case')
figure(['C', 'C_shift2mm', 'C_tilt5deg'], 'C', R + '/figs_ms/fig5_positioning_atlas.png', 'peak intensity / brain peak of case C')
