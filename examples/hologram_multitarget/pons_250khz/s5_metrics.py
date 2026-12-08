#!/usr/bin/env python3
"""Step 5: focal metrics from the full-wave runs. Brain = intracranial (not bone, not exterior water). The brain peak excludes tissue within 5 mm of bone.
Tumour model = 8 mm radius sphere at the centre point (it holds the seven target points)."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import fw
import skull_transparency as st
T = json.load(open(fw.R + '/data/targets.json')); tv = np.array(T['vox']); THR = T['bone_threshold']
c = np.load(fw.R + '/data/c_1mm.npy'); rec = np.load(fw.R + '/data/recorders_inward.npy')
if not os.path.exists(fw.R + '/data/brain_mask.npy'):
    np.save(fw.R + '/data/brain_mask.npy', (~st.exterior_water(c, tv[0], THR)) & (c <= THR))
brain = np.load(fw.R + '/data/brain_mask.npy')
from scipy.ndimage import distance_transform_edt
db = distance_transform_edt(c <= THR)[tuple(rec.T)]
inb_all = brain[tuple(rec.T)]
inb = inb_all & (db >= 5.0)          # brain peak away from the 1 mm-grid near-bone field (tumour is >= 5 mm from bone)
c0v = np.rint(tv[0]).astype(int)
# tumour = the MNI shape mapped onto the grid (affine fitted to the MNI -> grid map around the target)
sys.path.insert(0, '/celerina/gfp/mfs/tuba/src'); from tuba.species import human
CLO = np.array(json.load(open('/celerina/gfp/mfs/fullwave2_transcranial_aperturegrowth/halle_hemis_tr_6ppw/meta.json'))['crop_lo_ds'], float)
def mni2c(m):
    ras = human.mni_ras_to_halle_ras(np.atleast_2d(np.asarray(m, float)))
    return ((np.asarray(human.halle_ras_to_nrrd_voxel_mm(ras)) / 0.125 / 2) - CLO - 1.5) / 4 + T['pad']
cloud = np.array(T['mni'][0]) + np.random.default_rng(0).uniform(-40, 40, (400, 3)); cc = mni2c(cloud)
Aff, *_ = np.linalg.lstsq(np.c_[cc, np.ones(len(cc))], cloud, rcond=None)
rec_mni = np.c_[rec, np.ones(len(rec))] @ Aff
shape = np.load(fw.R + '/data/shape_mni.npy').astype(int); lo = shape.min(0)
grid = np.zeros(shape.max(0) - lo + 1, bool); grid[tuple((shape - lo).T)] = True
q = np.rint(rec_mni).astype(int) - lo; ok = np.all((q >= 0) & (q < grid.shape), axis=1)
tum = np.zeros(len(rec), bool); tum[ok] = grid[tuple(q[ok].T)]; tum &= inb_all
print('tumour voxels on the grid', int(tum.sum()), '(MNI shape', len(shape), 'mm^3)')
np.save(fw.R + '/data/tumour_rec_mask.npy', tum)
inbox = np.all(np.abs(rec - c0v) <= 34, axis=1)
idx_pts = [int(np.argmin(np.linalg.norm(rec - np.rint(t), axis=1))) for t in tv]
M = {}
for name in ('A', 'B', 'C1', 'Ceq', 'C', 'C_shift2mm', 'C_tilt5deg'):
    p = np.load(fw.R + f'/data/inward_{name}.npz')['pmax'].astype(float)
    pk = p[inb].max(); kpk = np.flatnonzero(inb)[np.argmax(p[inb])]
    half = inb & inbox & (p >= 0.5 * pk)
    M[name] = dict(peak_brain_raw_Pa=float(p[inb_all].max()), peak_brain_Pa=pk, peak_loc_mm_from_centre=float(np.linalg.norm(rec[kpk] - tv[0])),
                   p_points_Pa=p[idx_pts].tolist(), p_points_min_Pa=float(p[idx_pts].min()),
                   tumour_mean_Pa=float(p[tum].mean()), tumour_min_Pa=float(p[tum].min()),
                   tumour_cov_6dB=float((p[tum] >= 0.5 * pk).mean()),
                   tumour_mean_over_peak=float(p[tum].mean() / pk),
                   vol_6dB_mL=float(half.sum() * 1e-3), vol_6dB_in_tumour=float((half & tum).sum() / max(half.sum(), 1)))
    m = M[name]
    print(f"{name:11s} peak {pk:6.2f} Pa ({m['peak_loc_mm_from_centre']:4.1f} mm from centre) | points min {m['p_points_min_Pa']:5.2f} "
          f"| tumour mean {m['tumour_mean_Pa']:5.2f} min {m['tumour_min_Pa']:5.2f} Pa, mean/peak {m['tumour_mean_over_peak']:.2f}, "
          f"cov(>=-6dB of peak) {m['tumour_cov_6dB']:.2f} | -6dB vol {m['vol_6dB_mL']:.2f} mL, in tumour {m['vol_6dB_in_tumour']:.2f}")
json.dump(M, open(fw.R + '/data/metrics.json', 'w'), indent=1)
