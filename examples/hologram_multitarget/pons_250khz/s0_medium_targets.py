#!/usr/bin/env python3
"""250 kHz case study, step 0: 1 mm medium (4x4x4 block mean of the 0.25 mm graded Halle map, 6.16 PPW
at 250 kHz), pons target points in MNI, their domain voxels, and the outer-table surface recorders."""
import json, sys, numpy as np
sys.path.insert(0, '/celerina/gfp/mfs/skull_transparency/runs/rebuild_6ppw_graded')   # lab-internal: MNI frame of the Halle CT
import skull_transparency as st
import ctx500_position_tool as tool
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_20261208'
D = '/celerina/gfp/mfs/fullwave2_transcranial_aperturegrowth/halle_hemis_tr_6ppw'
NF = (652, 814, 650); B = 4; THR = 1600.0; PAD = 30   # water pad (voxels) on every side
import os
if os.path.exists(R + '/data/c_1mm.npy') and np.load(R + '/data/c_1mm.npy', mmap_mode='r').shape[0] > 170:
    c = np.load(R + '/data/c_1mm.npy')
else:
  c = np.fromfile(D + '/halle_c_graded.f32', '<f4').reshape(NF, order='F')
  n = [s // B for s in NF]
  c = c[:n[0] * B, :n[1] * B, :n[2] * B].reshape(n[0], B, n[1], B, n[2], B).mean((1, 3, 5)).astype(np.float32)
  c = np.pad(c, PAD, constant_values=1540.0)
  np.save(R + '/data/c_1mm.npy', c)
print('coarse grid', c.shape, 'c range', float(c.min()), float(c.max()), 'bone vox', int((c > THR).sum()))
frame = tool.Frame()
def mni2c(m):   # fine domain voxel -> coarse voxel (block centre at 4i + 1.5)
    return (np.asarray(frame.mni2dom(m), float) - 1.5) / B + PAD
CEN = np.array([0.0, -27.0, -32.0])                          # mid pons (MNI)
OFF = [(0, 0, 0), (8, 0, 0), (-8, 0, 0), (0, 8, 0), (0, -8, 0), (0, 0, 8), (0, 0, -8)]
names = ['centre', 'left', 'right', 'anterior', 'posterior', 'superior', 'inferior']
# MNI x is +right in RAS; anatomical left = -x
mni = [CEN + np.array([-o[0], o[1], o[2]]) for o in OFF]
tv = np.array([mni2c(m) for m in mni])
for nm, m, v in zip(names, mni, tv):
    iv = np.rint(v).astype(int)
    print(f'{nm:9s} MNI {m.tolist()} -> vox {np.round(v, 1).tolist()}  c={float(c[tuple(iv)]):.0f}')
# outer-table surface around the centre target, recorders 1.5 mm outside the bone
surf, rhat = st.extract_external_surface(c, tv[0], THR, probe_vox=2.5)
keep = st.outer_table_mask(c, surf, tv[0], THR, min_channel_vox=2.0)
surf, rhat = surf[keep], rhat[keep]
rec = np.unique(np.rint(surf + 1.5 * rhat).astype(int), axis=0)
rec = rec[np.all((rec >= 0) & (rec < np.array(c.shape)), axis=1)]
rec = rec[c[tuple(rec.T)] < THR]
print('outer-table patches', int(keep.sum()), 'of', len(keep), ' recorders', len(rec))
np.save(R + '/data/surf_vox.npy', surf.astype(np.float32)); np.save(R + '/data/recorders_surface.npy', rec)
json.dump({'names': names, 'mni': [m.tolist() for m in mni], 'vox': tv.tolist(), 'dx_mm': 1.0,
           'f0_hz': 250e3, 'bone_threshold': THR, 'block': B,
           'pad': PAD, 'note': 'coarse voxel = (fine 0.25 mm domain voxel - 1.5)/4 + pad'}, open(R + '/data/targets.json', 'w'), indent=1)
