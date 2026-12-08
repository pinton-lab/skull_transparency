#!/usr/bin/env python3
"""Target shape: pons (Harvard-Oxford brainstem, prob >= 50%, pontine levels MNI z -44..-18, y >= -40)
plus both middle cerebellar peduncles, modelled as 5 mm radius tubes from the lateral pons
(+-10, -30, -30) to the cerebellar white matter (+-22, -50, -34). Lens design points: farthest-point
sampling at >= 9 mm, starting at the pons centre (0, -27, -32)."""
import json, sys, numpy as np, nibabel as nib, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/celerina/gfp/mfs/tuba/src'); from tuba.species import human
N = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
O = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_20261208'
HO = '/home/gfp/nilearn_data/fsl/data/atlases/HarvardOxford/HarvardOxford-sub-prob-1mm.nii.gz'
T1 = '/celerina/gfp/mfs/neuromod_parameters/templates/mni152_icbm_2009a/mni_icbm152_t1_tal_nlin_sym_09a.nii'
ho = nib.load(HO); bs = ho.get_fdata()[..., 7] >= 50                 # label index 7 = Brain-Stem
ijk = np.argwhere(bs); xyz = (ho.affine @ np.c_[ijk, np.ones(len(ijk))].T)[:3].T
pons = xyz[(xyz[:, 2] >= -44) & (xyz[:, 2] <= -18) & (xyz[:, 1] >= -40)]
g = np.stack(np.meshgrid(np.arange(-40, 41.), np.arange(-70, 1.), np.arange(-60, 1.), indexing='ij'), -1).reshape(-1, 3)
def tube(a, b, r):
    a, b = np.array(a, float), np.array(b, float); d = b - a; t = np.clip(((g - a) @ d) / (d @ d), 0, 1)
    return g[np.linalg.norm(g - (a + t[:, None] * d), axis=1) <= r]
mcp = np.vstack([tube((s * 10, -30, -30), (s * 22, -50, -34), 5.0) for s in (-1, 1)])
shape = np.unique(np.rint(np.vstack([pons, mcp])).astype(int), axis=0).astype(float)
print('shape voxels (1 mm^3)', len(shape), ' extent x', shape[:, 0].min(), shape[:, 0].max(),
      'y', shape[:, 1].min(), shape[:, 1].max(), 'z', shape[:, 2].min(), shape[:, 2].max())
pts = [np.array([0.0, -27.0, -32.0])]                                 # pons centre first
d = np.linalg.norm(shape - pts[0], axis=1)
while True:
    k = int(np.argmax(d))
    if d[k] < 9.0: break
    pts.append(shape[k]); d = np.minimum(d, np.linalg.norm(shape - shape[k], axis=1))
# pull each sample inward to the mean of the shape voxels within 4 mm (keeps points off the boundary)
P = np.array(pts); P[1:] = np.array([shape[np.linalg.norm(shape - p, axis=1) <= 4].mean(0) for p in P[1:]])
print('design points', len(P))
CLO = np.array(json.load(open('/celerina/gfp/mfs/fullwave2_transcranial_aperturegrowth/halle_hemis_tr_6ppw/meta.json'))['crop_lo_ds'], float)
PAD = json.load(open(O + '/data/targets.json'))['pad']
def mni2c(m):
    ras = human.mni_ras_to_halle_ras(np.atleast_2d(np.asarray(m, float)))
    return ((np.asarray(human.halle_ras_to_nrrd_voxel_mm(ras)) / 0.125 / 2) - CLO - 1.5) / 4 + PAD
vox = mni2c(P); c = np.load(N + '/data/c_1mm.npy', mmap_mode='r')
cv = np.array([c[tuple(np.rint(v).astype(int))] for v in vox]); print('c at points (all water/tissue?)', cv.min(), cv.max())
names = ['centre'] + [f'p{i:02d}' for i in range(1, len(P))]
np.save(N + '/data/shape_mni.npy', shape)
T = json.load(open(O + '/data/targets.json'))
T.update(names=names, mni=P.tolist(), vox=vox.tolist(), shape='pons + bilateral middle cerebellar peduncles')
json.dump(T, open(N + '/data/targets.json', 'w'), indent=1)
# QC on the MNI T1
t1 = nib.load(T1); inv = np.linalg.inv(t1.affine); dat = t1.get_fdata()
from scipy.ndimage import map_coordinates
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), facecolor='black'); HW = 40
for a, (axis, nm, dA, dB) in zip(axs, ((2, 'axial z=-32', 0, 1), (1, 'coronal y=-35', 0, 2), (0, 'sagittal x=12', 1, 2))):
    cen = np.array([0, -35, -32.0]); cen[axis] = {2: -32, 1: -35, 0: 12}[axis]
    u = np.linspace(-HW, HW, 321); A_, B_ = np.meshgrid(u, u, indexing='ij'); pp = np.zeros((A_.size, 3))
    pp[:, dA] = A_.ravel() + cen[dA]; pp[:, dB] = B_.ravel() + cen[dB]; pp[:, axis] = cen[axis]
    bg = map_coordinates(dat, (inv @ np.c_[pp, np.ones(len(pp))].T)[:3], order=1).reshape(A_.shape)
    a.imshow(bg.T, cmap='gray', origin='lower', extent=[-HW + cen[dA], HW + cen[dA], -HW + cen[dB], HW + cen[dB]])
    sl = shape[np.abs(shape[:, axis] - cen[axis]) <= 0.5]
    a.scatter(sl[:, dA], sl[:, dB], s=4, color='#ff9a3c', alpha=0.45, lw=0)
    pk = P[np.abs(P[:, axis] - cen[axis]) <= 4]
    a.plot(pk[:, dA], pk[:, dB], '+', color='cyan', ms=9, mew=1.6)
    a.set_title(nm, color='w'); a.tick_params(colors='0.7', labelsize=7)
fig.suptitle(f'target shape ({len(shape)/1000:.1f} mL) and {len(P)} lens design points (cyan, within 4 mm of the slice)', color='w')
fig.savefig(N + '/figs/shape_qc.png', dpi=110, facecolor='black', bbox_inches='tight')
