#!/usr/bin/env python3
"""Step 2: transparency maps (one per pons point) and transducer poses at 250 kHz.
Transducer placeholder: spherical bowl, 64 mm aperture, 63.2 mm radius of curvature, 20 mm central hole,
phase-only lens (objective="amplitude"). Legal pose: whole bowl inside the grid, in the water outside
the head and >= 6 mm from bone (scalp + coupling), >= 20 mm from the ear centres, beam-axis incidence
<= 35 deg, no approach from more than 35 deg below horizontal and no element below MNI z = -65
(the CT stops at the skull base, so the neck and shoulders are not in the model). Cases: A = closest legal window, straight at the centre (no map); B = best pose for the
centre point; C = best joint pose for all seven points (harmonic combination)."""
import json, sys, os, itertools, numpy as np
from scipy.ndimage import distance_transform_edt
sys.path.insert(0, '/celerina/gfp/mfs/skull_transparency/runs/rebuild_6ppw_graded')
sys.path.insert(0, os.path.dirname(__file__)); import fw
import skull_transparency as st
from skull_transparency.transducer import build_cap_pose
from scipy.spatial import cKDTree
import ctx500_position_tool as tool
R = fw.R; T = json.load(open(R + '/data/targets.json')); THR = T['bone_threshold']; PAD = T['pad']
ROC, APER, HOLE, CLEAR, INC_MAX = 63.2, 64.0, 20.0, 6.0, 35.0
EL_MIN, Z_MNI_MIN = -35.0, -65.0
HALF = float(np.degrees(np.arcsin(APER / 2 / ROC)))
c = np.load(R + '/data/c_1mm.npy'); shp = np.array(c.shape)
tv = np.array(T['vox']); names = T['names']
surf = np.load(R + '/data/surf_vox.npy').astype(float); rec = np.load(R + '/data/recorders_surface.npy')
bone = c > THR
ext = st.exterior_water(c, tv[0], THR)
dist_bone = distance_transform_edt(~bone)
frame = tool.Frame()
zs = np.array([(np.asarray(frame.mni2dom([0, -27, z]), float)[2] - 1.5) / 4 + PAD for z in (-60.0, 0.0)])
def vz2mni(vz):          # domain z voxel -> MNI z (linear, from two mapped points)
    return -60.0 + (np.asarray(vz) - zs[0]) * 60.0 / (zs[1] - zs[0])
ears = np.array([(np.asarray(frame.mni2dom(z.center_mm), float) - 1.5) / 4 + PAD for z in st.EAR_ZONES])
# ---- transparency maps -> CapFields ----
nrm = st.true_normals(c, surf, THR, 1.0)
rh0 = surf - tv[0]; rh0 /= np.linalg.norm(rh0, axis=1, keepdims=True)
j = cKDTree(rec).query(surf + 1.5 * rh0)[1]
fields, tmaps = [], []
for k, nm in enumerate(names):
    s = np.load(R + f'/data/surface_{nm}.npz'); P = s['Pmax'][j]; I = s['Iint'][j]
    d = surf - tv[k]; rad = np.linalg.norm(d, axis=1); rhat = d / rad[:, None]
    Ipk = st.peak_intensity(P, 1000.0, 1540.0) / 1e4
    reg = st.Registration(R_mni_to_sim=np.diag([-1.0, 1, 1]), dx_mm=1.0,
                          target_mni_mm=np.array(T['mni'][k]), target_fullres_voxel=tv[k])
    tm = st.TransparencyMap(surf_vox=surf, rhat=rhat, true_normal=nrm, Iint=I, Pmax=P, Ipk_Wcm2=Ipk,
                            rad_mm=rad, value=st.distance_correct(Ipk, rad), registration=reg, meta={})
    tmaps.append(tm); fields.append(st.CapField.from_transparency_map(tm))
np.savez(R + '/data/maps.npz', surf=surf, normal=nrm, **{f'value_{n}': t.value for n, t in zip(names, tmaps)},
         **{f'Pmax_{n}': t.Pmax for n, t in zip(names, tmaps)})
# ---- helpers ----
def hole_weight(pts):
    """0 inside the central hole: points closer than HOLE/2 to the bowl axis (PCA of the cap)."""
    m = pts.mean(0); u, s, vt = np.linalg.svd(pts - m, full_matrices=False); ax = vt[-1]
    r = np.linalg.norm(np.cross(pts - m, ax), axis=1)
    return (r >= HOLE / 2).astype(float)
def bone_ray_test(pts, t, n=160, chunk=4000):
    keep = np.zeros(len(pts), bool); s = np.linspace(0, 1, n)[:, None, None]
    for i in range(0, len(pts), chunk):
        q = np.clip(np.rint(t + s * (pts[i:i + chunk] - t)).astype(int), 0, shp - 1)
        keep[i:i + chunk] = bone[q[..., 0], q[..., 1], q[..., 2]].any(axis=0)
    return keep
def cap(pose, density=0.5):
    pts, focus, apex, aim = build_cap_pose(tv[0], pose, ROC, 1.0, half_angle_deg=HALF, density=density)
    return np.unique(np.round(pts).astype(int), axis=0).astype(float), apex
def legal_geom(pose):
    pts, apex = cap(pose)
    if np.any(pts < 2) or np.any(pts > shp - 3): return False
    q = pts.astype(int)
    if not ext[tuple(q.T)].all() or dist_bone[tuple(q.T)].min() < CLEAR: return False
    if np.min(np.linalg.norm(pts[:, None, :] - ears[None], axis=2)) < 20.0: return False
    if pose.el_deg < EL_MIN or np.min(vz2mni(pts[:, 2])) < Z_MNI_MIN: return False   # neck and shoulders
    return True
KW = dict(roc_mm=ROC, aperture_mm=APER, objective="amplitude", element_weight=hole_weight)
def score(pose, which, density=0.5):
    if which == 'single':
        return st.score_cap_pose(fields[0], pose, bone_ray_test, density=density, **KW)
    return st.score_cap_pose_multi(fields, pose, bone_ray_test, density=density, combine='harmonic', **KW)
# ---- coarse search ----
radii = np.arange(70.0, 111.0, 5.0)
res = []
for az, el in itertools.product(np.arange(-180.0, 180.0, 10.0), np.arange(-60.0, 61.0, 10.0)):
    for r in radii:                                  # closest legal standoff for this direction
        p = st.CapPose(az, el, r, 0.0, 0.0)
        if legal_geom(p): break
    else:
        continue
    s1, sm = score(p, 'single'), score(p, 'multi')
    if s1['window_incidence_deg'] > INC_MAX: continue
    res.append((az, el, r, s1['J_cap'], sm['J_cap'], s1['n_kept'], s1['n_cap']))
res = np.array(res); np.save(R + '/data/pose_scan.npy', res)
print('legal directions', len(res))
def refine(best, which):
    b = st.CapPose(*best)
    bs = score(b, which)['J_cap']
    for daz, delv, dr, tl, yw in itertools.product((-5, 0, 5), (-5, 0, 5), (0, 5, 10), (-10, 0, 10), (-10, 0, 10)):
        p = st.CapPose(b.az_deg + daz, b.el_deg + delv, b.radius_mm + dr, tl, yw)
        if not legal_geom(p): continue
        s = score(p, which)
        if s['window_incidence_deg'] <= INC_MAX and s['J_cap'] > bs: b, bs = p, s['J_cap']
    return b
kA = int(np.argmin(res[:, 2] + 1e-3 * np.abs(res[:, 1])))     # closest legal standoff
A = st.CapPose(res[kA, 0], res[kA, 1], res[kA, 2], 0.0, 0.0)
B = refine(tuple(res[int(np.argmax(res[:, 3])), :3]) + (0.0, 0.0), 'single')
Cp = refine(tuple(res[int(np.argmax(res[:, 4])), :3]) + (0.0, 0.0), 'multi')
out = {}
for nm, p in (('A', A), ('B', B), ('C', Cp)):
    s1, sm = score(p, 'single', 1.0), score(p, 'multi', 1.0)
    out[nm] = dict(pose=dict(az_deg=p.az_deg, el_deg=p.el_deg, radius_mm=p.radius_mm, tilt_deg=p.tilt_deg,
                             yaw_deg=p.yaw_deg),
                   J_single=s1['J_cap'], J_joint=sm['J_cap'], J_targets=sm['J_targets'],
                   power_fraction=sm.get('power_fraction'), n_cap=s1['n_cap'], n_dropped=s1['n_dropped'],
                   window_vox=np.asarray(s1['window_vox']).tolist(), incidence_deg=s1['window_incidence_deg'],
                   window_dist_mm=s1['window_dist_mm'])
    print(nm, out[nm]['pose'], 'J_single %.3g J_joint %.3g inc %.1f drop %d/%d' % (
        s1['J_cap'], sm['J_cap'], s1['window_incidence_deg'], s1['n_dropped'], s1['n_cap']), flush=True)
json.dump(out, open(R + '/data/poses.json', 'w'), indent=1)
