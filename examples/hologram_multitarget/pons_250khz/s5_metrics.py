#!/usr/bin/env python3
"""Step 5: focal metrics from the full-wave runs. Brain = intracranial (not bone, not exterior water).
Tumour model = 8 mm radius sphere at the centre point (it holds the seven target points)."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import fw
import skull_transparency as st
T = json.load(open(fw.R + '/data/targets.json')); tv = np.array(T['vox']); THR = T['bone_threshold']
c = np.load(fw.R + '/data/c_1mm.npy'); rec = np.load(fw.R + '/data/recorders_inward.npy')
if not os.path.exists(fw.R + '/data/brain_mask.npy'):
    np.save(fw.R + '/data/brain_mask.npy', (~st.exterior_water(c, tv[0], THR)) & (c <= THR))
brain = np.load(fw.R + '/data/brain_mask.npy')
inb = brain[tuple(rec.T)]
c0v = np.rint(tv[0]).astype(int)
r = np.linalg.norm(rec - tv[0], axis=1); tum = (r <= 8.0) & inb
inbox = np.all(np.abs(rec - c0v) <= 24, axis=1)
idx_pts = [int(np.argmin(np.linalg.norm(rec - np.rint(t), axis=1))) for t in tv]
M = {}
for name in ('A', 'B', 'C1', 'Ceq', 'C', 'C_shift2mm', 'C_tilt5deg'):
    p = np.load(fw.R + f'/data/inward_{name}.npz')['pmax'].astype(float)
    pk = p[inb].max(); kpk = np.flatnonzero(inb)[np.argmax(p[inb])]
    half = inb & inbox & (p >= 0.5 * pk)
    M[name] = dict(peak_brain_Pa=pk, peak_loc_mm_from_centre=float(np.linalg.norm(rec[kpk] - tv[0])),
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
