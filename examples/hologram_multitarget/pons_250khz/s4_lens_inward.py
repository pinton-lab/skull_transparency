#!/usr/bin/env python3
"""Step 4: lens design (phase only, uniform amplitude) and full-wave focus through the skull.
Lens phase phi_i is applied as a delay tau_i = -phi_i / omega mod T on a 12-cycle tone burst,
1 Pa per element. Single focus: phi = -arg H_centre. Multi-focus: Ceq = arg sum_k a_k conj(H_k) with real weights a_k iterated to equal predicted focal
pressures |sum_i H_k,i e^{i phi_i}|; C = the phase that maximises sum_k log|p_k| (balanced).
Runs: A, B (single focus), C1 (C pose, single focus), C (multi), C_shift2mm, C_tilt5deg (C lens moved).
Recorders: a 49 mm box around the centre point and three whole-grid planes through it.
Writes data/inward_<run>.npz (pmax at the recorders) and data/lens.npz."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import fw
T = json.load(open(fw.R + '/data/targets.json')); tv = np.array(T['vox']); c0v = np.rint(tv[0]).astype(int)
shp = np.load(fw.R + '/data/c_1mm.npy', mmap_mode='r').shape
NCYC, TAPER = 12, 0.25
def lens_single(H0): return -np.angle(H0)
def lens_multi(H, iters=200):
    a = np.ones(len(H))
    for _ in range(iters):
        phi = np.angle((a[:, None] * np.conj(H)).sum(0))
        p = np.abs((H * np.exp(1j * phi)).sum(1))
        a *= (p.mean() / p) ** 0.5
    return phi, a, p
def predicted(H, phi): return np.abs((H * np.exp(1j * phi)).sum(1))
def lens_logsum(H, phi0, iters=3000, lr=0.05):
    """phase-only lens maximising sum_k log|p_k| (balanced: no focus is sacrificed, none forced equal)"""
    phi = phi0.copy(); m = np.zeros_like(phi); v = np.zeros_like(phi)
    for t in range(1, iters + 1):
        E = H * np.exp(1j * phi); p = E.sum(1)
        g = (np.real(np.conj(p)[:, None] * 1j * E) / np.abs(p)[:, None] ** 2).sum(0)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        phi += lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
    return phi
# recorders: box + planes
g = np.arange(-34, 35)
box = (c0v + np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3))
planes = []
for ax in range(3):
    o = [a for a in range(3) if a != ax]
    G = np.stack(np.meshgrid(np.arange(shp[o[0]]), np.arange(shp[o[1]]), indexing='ij'), -1).reshape(-1, 2)
    P = np.empty((len(G), 3), int); P[:, ax] = c0v[ax]; P[:, o[0]] = G[:, 0]; P[:, o[1]] = G[:, 1]
    planes.append(P)
rec = np.unique(np.vstack([box] + planes), axis=0)
np.save(fw.R + '/data/recorders_inward.npy', rec)
def burst_rows(tau):
    T0 = 1 / fw.F0; n = int(np.ceil((NCYC * T0 + T0) / fw.DT)); t = np.arange(n) * fw.DT
    L = NCYC * T0
    out = np.zeros((len(tau), n), np.float32)
    for i, ti in enumerate(tau):
        u = t - ti; m = (u >= 0) & (u < L); x = u[m] / L
        w = np.ones_like(x); e = x < TAPER / 2; w[e] = 0.5 * (1 - np.cos(2 * np.pi * x[e] / TAPER))
        e = x > 1 - TAPER / 2; w[e] = 0.5 * (1 - np.cos(2 * np.pi * (1 - x[e]) / TAPER))
        out[i, m] = w * np.sin(2 * np.pi * fw.F0 * u[m])
    return out
def rotm(axis, deg):
    a = np.deg2rad(deg); k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
HA, HB, HC = (np.load(fw.R + f'/data/H_{c}.npz') for c in 'ABC')
phiA = lens_single(HA['H'][0]); phiB = lens_single(HB['H'][0]); phiC1 = lens_single(HC['H'][0])
phiCeq, aC, pC = lens_multi(HC['H'])
phiC = lens_logsum(HC['H'], phiC1)
lens = dict(phiA=phiA, phiB=phiB, phiC1=phiC1, phiC=phiC, phiCeq=phiCeq, aC=aC, pred_C_equal=predicted(HC['H'], phiCeq),
            pred_C_multi=predicted(HC['H'], phiC), pred_C_single=predicted(HC['H'], phiC1))
np.savez(fw.R + '/data/lens.npz', **lens)
print('predicted focal pressure at the 7 points, C pose: single-focus lens',
      np.round(lens['pred_C_single'] / lens['pred_C_single'].max(), 2), ' multi',
      np.round(lens['pred_C_multi'] / lens['pred_C_single'].max(), 2), ' weights', np.round(aC / aC.max(), 2), flush=True)
aimC, apexC = HC['aim'], HC['apex']
u = np.cross(aimC, [0, 0, 1.0]); u /= np.linalg.norm(u)
runs = {'A': (HA['elem'], phiA), 'B': (HB['elem'], phiB), 'C1': (HC['elem'], phiC1), 'Ceq': (HC['elem'], phiCeq), 'C': (HC['elem'], phiC),
        'C_shift2mm': (HC['elem'] + 2.0 * u, phiC),
        'C_tilt5deg': ((HC['elem'] - apexC) @ rotm(u, 5.0).T + apexC, phiC)}
gpu = fw.pick_gpu(); print('GPU', gpu, flush=True)
for name, (el, phi) in runs.items():
    out = fw.R + f'/data/inward_{name}.npz'
    if os.path.exists(out): continue
    run = fw.R + f'/runs/in_{name}'
    tau = np.mod(-phi, 2 * np.pi) / (2 * np.pi * fw.F0)      # a delay tau has phasor exp(-i w tau) = exp(i phi)
    ic = burst_rows(tau)
    dur = ic.shape[1] * fw.DT + 1.15 * np.linalg.norm(rec[:, None, :] - el[::50][None], axis=2).max() * fw.DX / fw.C0
    fw.setup(run, np.rint(el), rec, ic, dur, modT=2)
    fw.solve(run, gpu)
    G, dt = fw.genout(run)
    np.savez(out, pmax=np.abs(G).max(0).astype(np.float32), elem=el)
    os.remove(run + '/genout.dat'); print(name, 'done frames', G.shape[0], flush=True)
