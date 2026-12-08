"""Thin wrapper around the verified skull_transparency.sim launch_core for the 1 mm, 250 kHz runs."""
import os, shutil, subprocess, sys, numpy as np
from skull_transparency.sim.launch_core import launch_core
from skull_transparency.sim import _common as C, fwio
from skull_transparency.sim.mlcompat import transmit_pulse, matlab_round
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
BIN = 'fullwave2_3d_Aexp_genout_cuda_aperturegrowth_opt'
C0, F0, DX, CFL = 1540.0, 250e3, 1e-3, 0.2
OMEGA0 = 2 * np.pi * F0; PPW = C0 / F0 / DX; DT = DX * CFL / C0
_c = None
def medium():
    global _c
    if _c is None:
        _c = np.load(R + '/data/c_1mm.npy').astype(np.float64)
    return _c

def setup(run, src_vox, rec_vox, icmat, duration, modT=2):
    """src_vox (n,3) sources driven by icmat (n, nTic) [Pa]; rec_vox (m,3) recorders."""
    os.makedirs(run, exist_ok=True)
    c = medium(); rho = C.rho_from_c(c); N = c.shape
    inc = C.array_outcoords(np.asarray(src_vox, float)); outc = C.array_outcoords(np.asarray(rec_vox, float))
    icmat = np.ascontiguousarray(np.asarray(icmat, np.float32))
    cwd = os.getcwd(); os.chdir(run)
    try:
        fwio.writeVabs("int", modT, "modT", 1, "modX", 1, "modY", 1, "modZ")
        launch_core(C0, OMEGA0, N[0] * DX, N[1] * DX, N[2] * DX, duration, 1.0, PPW, CFL,
                    c, rho, inc, outc, icmat.shape[1], attenuation=True)
        fwio.writeVabs("int", icmat.shape[1], "nTic"); fwio.writeVabs("int", 0, "ncoords_add")
        icmat.astype('<f4').tofile("icmat.dat")
        np.savez("rw.npz", src=src_vox, rec=rec_vox, modT=modT, duration=duration, dt=DT)
    finally:
        os.chdir(cwd)
    shutil.copyfile('/celerina/gfp/mfs/fullwave2_3d/' + BIN, run + '/' + BIN); os.chmod(run + '/' + BIN, 0o755)

def solve(run, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu')
    for f in ('genout.dat',):
        if os.path.exists(run + '/' + f): os.remove(run + '/' + f)
    with open(run + '/solver.log', 'w') as log:
        subprocess.run(['./' + BIN], cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    ok = 'Done.' in open(run + '/solver.log').read()
    for f in ('c', 'K', 'beta', 'dcmap', 'Aexp', 'rho'):      # regenerable medium maps
        p = f'{run}/{f}.dat'
        if os.path.exists(p): os.remove(p)
    if os.path.exists(run + '/' + BIN): os.remove(run + '/' + BIN)
    if not ok: raise RuntimeError(f'solve failed in {run}, see solver.log')

def genout(run):
    rw = np.load(run + '/rw.npz'); m = len(rw['rec'])
    nRun = os.path.getsize(run + '/genout.dat') // 4 // m
    return np.fromfile(run + '/genout.dat', '<f4').reshape(nRun, m), float(rw['dt']) * int(rw['modT'])

def point_pulse(duration):
    nT = int(matlab_round(duration / DT))
    icvec, nTic = transmit_pulse(nT, duration, OMEGA0, 1.0)
    return icvec[:nTic]

def phasor(g, dt, f=F0):
    """complex amplitude at f of each column (single-frequency DFT over the record)"""
    t = np.arange(g.shape[0]) * dt
    return (np.exp(-2j * np.pi * f * t) @ g.astype(np.float64)) * 2 / g.shape[0]

def pick_gpu(max_used_mib=8000):
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        i, u = [int(x) for x in line.split(',')]
        if u < max_used_mib: return i
    raise RuntimeError('no free GPU: ' + out)
