#!/usr/bin/env python3
"""Step 3: outward runs from the pons points to the bowl elements of each case (lens design data).
A and B: the centre point only. C: all seven points. Writes data/H_<case>.npz: element voxels and the
250 kHz phasor H[k, i] from point k to element i."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import fw
import skull_transparency as st
from skull_transparency.transducer import build_cap_pose
T = json.load(open(fw.R + '/data/targets.json')); P = json.load(open(fw.R + '/data/poses.json'))
tv = np.array(T['vox']); ROC, APER, HOLE = 63.2, 64.0, 20.0
HALF = float(np.degrees(np.arcsin(APER / 2 / ROC)))
gpu = fw.pick_gpu(); print('GPU', gpu, flush=True)
for case, ks in (('A', [0]), ('B', [0]), ('C', range(len(T['names'])))):
    out = fw.R + f'/data/H_{case}.npz'
    if os.path.exists(out): continue
    pose = st.CapPose(**P[case]['pose'])
    pts, focus, apex, aim = build_cap_pose(tv[0], pose, ROC, 1.0, half_angle_deg=HALF, density=1.0)
    pts = np.unique(np.round(pts).astype(int), axis=0).astype(float)
    r = np.linalg.norm(np.cross(pts - apex, aim), axis=1)            # distance from the bowl axis
    elem = pts[r >= HOLE / 2]
    H = []
    for k in ks:
        run = fw.R + f'/runs/out_cap_{case}_{T["names"][k]}'
        src = fw.C.source_sphere(np.rint(tv[k]), 1)[:, :3]
        dur = 1.84 * np.linalg.norm(elem - tv[k], axis=1).max() * fw.DX
        dur = dur / fw.C0 * 1.0 if False else 1.84 * np.linalg.norm(elem - tv[k], axis=1).max() * fw.DX / fw.C0
        fw.setup(run, src, elem, np.tile(fw.point_pulse(dur), (len(src), 1)), dur, modT=2)
        fw.solve(run, gpu)
        g, dt = fw.genout(run); H.append(fw.phasor(g, dt)); os.remove(run + '/genout.dat')
        print(case, T['names'][k], 'elements', len(elem), flush=True)
    np.savez(out, elem=elem, apex=apex, aim=aim, focus=focus, H=np.array(H), targets=np.array(list(ks)))
