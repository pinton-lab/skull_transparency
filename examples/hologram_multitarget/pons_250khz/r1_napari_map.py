#!/usr/bin/env python3
"""Report Fig. 1 in the manuscript style (render_position_optimizer_v2.py): napari skull mesh from the
0.25 mm graded CT at mod 2, 250 kHz transparency (centre pons point) as the glow field, translucent bowl
dishes (C cyan, A pink), two 3-D views + the equirectangular unwrap. Run on DISPLAY=:1."""
import json, sys, time, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree, Delaunay
from skimage.measure import marching_cubes
import matplotlib; matplotlib.use('Agg')
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
R = '/celerina/gfp/mfs/skull_transparency/runs/kcl_250khz_shape_20261208'
MED = '/celerina/gfp/mfs/fullwave2_transcranial_aperturegrowth/halle_hemis_tr_6ppw/halle_c_graded.f32'
MEDN = (652, 814, 650); BONE = 1600.0; mod = 2; vmm = 0.5
T = json.load(open(R + '/data/targets.json')); PAD = T['pad']; tv = np.array(T['vox'])
def c2m(v): return ((np.asarray(v, float) - PAD) * 4 + 1.5) / mod          # coarse voxel -> mesh index
COLS = [[0.10,0.10,0.13],[0.42,0.18,0.30],[0.86,0.27,0.10],[1.0,0.66,0.10],[1.0,0.97,0.82]]
GLOW = LinearSegmentedColormap.from_list('glow', list(zip([0.0,0.20,0.48,0.74,1.0], COLS)))
GREY = [0.16, 0.16, 0.19]; CYAN = [0.30, 0.85, 1.0]; PINK = [1.0, 0.45, 0.75]
w, h = 980, 940; ELEV = 14.0; ZOOM = 0.95; NLON, NLAT, SIG = 288, 144, 2.2
def unit(v): return v / np.linalg.norm(v)
def rot(v, axis, deg):
    a = np.deg2rad(deg); k = axis / np.linalg.norm(axis)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k @ v) * (1 - np.cos(a))
def cap_surface(cv, prune=2.5):
    X = cv - cv.mean(0); _, _, vt = np.linalg.svd(X, full_matrices=False)
    f = Delaunay(X @ vt[:2].T).simplices
    e = [np.linalg.norm(cv[f[:, i]] - cv[f[:, (i + 1) % 3]], axis=1) for i in range(3)]
    em = np.maximum.reduce(e); med = np.median(np.concatenate(e))
    return cv, f[em < prune * med]
t0 = time.time()
M = np.load(R + '/data/maps.npz'); surf = M['surf']; val = M['value_centre']
from skull_transparency.surface import smooth_on_surface
from skull_transparency.surface_render import patch_surface
val = smooth_on_surface(surf, val, 1.5)                                    # along-surface 1.5 mm (voxel staircase)
fn = np.sqrt(np.maximum(val, 0)); fn = np.clip(fn / np.percentile(fn, 99.0), 0, 1)   # amplitude, normalised
rh = surf - tv[0]; rh /= np.linalg.norm(rh, axis=1, keepdims=True)
PS = patch_surface(surf, rh, fn, sigma_vox=1.6, bin_vox=1)                 # mesh of the patch sheet, gaussian splat
verts = c2m(PS.verts); faces = PS.faces; vfield = PS.vert_values
print(f'patch mesh {len(verts)} verts {len(faces)} faces ({time.time()-t0:.0f}s)', flush=True)
patches = c2m(surf)
clo, chi = float(np.percentile(fn, 8)), 1.0
vv = np.clip(vfield, clo, chi)
# unwrap (anatomical lon/lat about the mesh centre): S = +z, A = +y, left = +x
S, A, Lt = np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
cen = patches.mean(0); fn = vfield; dd = verts - cen;   # unwrap the smooth mesh, not the lattice patches
dd = dd + 0; dd /= np.linalg.norm(dd, axis=1, keepdims=True)
LAT = np.degrees(np.arcsin(np.clip(dd @ S, -1, 1))); LON = np.degrees(np.arctan2(dd @ Lt, dd @ A))
lon_e = np.linspace(-180, 180, NLON + 1); lat_e = np.linspace(-90, 90, NLAT + 1)
cov = gaussian_filter(np.histogram2d(LON, LAT, bins=[lon_e, lat_e])[0], 1.0, mode='wrap')
num = np.histogram2d(LON, LAT, bins=[lon_e, lat_e], weights=fn)[0]
mfield = gaussian_filter(num, SIG, mode='wrap') / np.maximum(gaussian_filter(np.histogram2d(LON, LAT, bins=[lon_e, lat_e])[0], SIG, mode='wrap'), 1e-9)
malpha = np.clip((cov / cov.max()) ** 0.5, 0, 1); malpha[cov < 0.02] = 0
def bowl_mesh(apex, aim, roc=63.2, aper=64.0, hole=20.0, nt=24, nphi=180):
    """exact spherical bowl (coarse voxels = mm) with its central hole, as a triangle mesh in mesh mm"""
    aim = unit(np.asarray(aim, float)); fo = np.asarray(apex, float) + roc * aim
    u = unit(np.cross(aim, [0, 0, 1.0])); v = np.cross(aim, u)
    th = np.linspace(np.arcsin(hole / 2 / roc), np.arcsin(aper / 2 / roc), nt); ph = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing='ij')
    pts = fo - roc * np.cos(T)[..., None] * aim + roc * np.sin(T)[..., None] * (np.cos(P)[..., None] * u + np.sin(P)[..., None] * v)
    idx = np.arange(nt * nphi).reshape(nt, nphi); f = []
    for i in range(nt - 1):
        for j in range(nphi):
            a0, a1, b0, b1 = idx[i, j], idx[i, (j + 1) % nphi], idx[i + 1, j], idx[i + 1, (j + 1) % nphi]
            f += [(a0, b0, a1), (a1, b0, b1)]
    return c2m(pts.reshape(-1, 3)) * vmm, np.array(f)
dishes = {}
for k, col in (('A', PINK), ('C', CYAN)):
    H = np.load(R + f'/data/H_{k}.npz')
    dishes[k] = (bowl_mesh(H['apex'], H['aim']), col, c2m(H['apex']))
def lonlat(p):
    d = unit(np.asarray(p) - cen); return float(np.degrees(np.arctan2(d @ Lt, d @ A))), float(np.degrees(np.arcsin(d @ S)))
import napari
from napari.utils import Colormap
from qtpy.QtCore import QCoreApplication
glowcm = Colormap([list(GLOW(x))[:3] + [1.0] for x in np.linspace(0, 1, 32)], name='glow')
def solid(cl, nm): return Colormap([cl + [1.0], cl + [1.0]], name=nm)
viewer = napari.Viewer(ndisplay=3, title='250 kHz map')
over = viewer.add_surface((verts * vmm, faces, vv), colormap=glowcm, contrast_limits=[clo, chi],
                          shading='smooth', name='map')
for k, ((cv, cf), col, ap) in dishes.items():
    viewer.add_surface((cv, cf, np.ones(len(cv))), colormap=solid(col, 'd' + k), contrast_limits=[0, 1],
                       shading='smooth', opacity=0.5, blending='translucent', name='dish ' + k)
viewer.window.resize(w + 200, h + 100)
for _ in range(8): QCoreApplication.processEvents(); time.sleep(0.05)
viewer.reset_view(); z0 = float(viewer.camera.zoom) * ZOOM; bc0 = verts.mean(0)
imgs = []
for k in ('C', 'A'):
    ctr = dishes[k][0][0].mean(0) / vmm
    n = unit(ctr - bc0); up0 = np.array([0, 0, 1.0]); up = unit(up0 - (up0 @ n) * n)
    horiz = np.cross(n, up); vd0 = rot(-n, horiz, ELEV); bc = bc0 + 0.25 * (ctr - bc0)
    viewer.camera.set_view_direction(view_direction=tuple(vd0), up_direction=tuple(up))
    viewer.camera.center = tuple(bc * vmm); viewer.camera.zoom = z0
    for _ in range(6): QCoreApplication.processEvents(); time.sleep(0.05)
    imgs.append(viewer.screenshot(canvas_only=True, flash=False, size=(h, w))[..., :3])
np.savez_compressed(R + '/figs_ms/r1_renders.npz', imgs=np.array(imgs), mfield=mfield, malpha=malpha,
                    clo=clo, lonA=lonlat(dishes['A'][2]), lonC=lonlat(dishes['C'][2]), lonT=lonlat(c2m(tv[0])))
print('renders saved', flush=True)
