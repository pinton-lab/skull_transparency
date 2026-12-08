#!/usr/bin/env python3
"""Step 1: one outward run per pons point (point source at the target), recorded at the outer-table
surface recorders. Writes data/surface_<name>.npz (Pmax, Iint, phasor at 250 kHz)."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import fw
T = json.load(open(fw.R + '/data/targets.json')); rec = np.load(fw.R + '/data/recorders_surface.npy')
gpu = fw.pick_gpu(); print('GPU', gpu, flush=True)
for name, tv in zip(T['names'], T['vox']):
    out = fw.R + f'/data/surface_{name}.npz'
    if os.path.exists(out): continue
    run = fw.R + f'/runs/out_surface_{name}'
    src = fw.C.source_sphere(np.rint(tv), 1)[:, :3]
    dmax = np.linalg.norm(rec - np.asarray(tv), axis=1).max() * fw.DX
    dur = 1.84 * dmax / fw.C0
    ic = fw.point_pulse(dur)
    fw.setup(run, src, rec, np.tile(ic, (len(src), 1)), dur, modT=2)
    fw.solve(run, gpu)
    g, dt = fw.genout(run)
    np.savez(out, Pmax=np.abs(g).max(0), Iint=(g.astype(np.float64) ** 2).sum(0) * dt,
             H=fw.phasor(g, dt), dt=dt, nT=g.shape[0])
    os.remove(run + '/genout.dat')
    print(name, 'done, frames', g.shape[0], flush=True)
