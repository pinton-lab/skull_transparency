"""Batched lattice-lookup scorer (many poses at once) and a coarse-to-fine pose search for reference() / own_best().

Backends: 'torch' (CUDA, used only when asked for or with backend='auto' and a GPU is present) and 'numpy' (CPU). The batched scorer computes, per pose and target, the quantities the optimiser needs (G_corr, coverage, air, window
fraction, face-to-scalp gap range, in-view test) exactly as scoring.score_target does in 'ray' projection, without the delay map.
GPU memory: at most (free - 6 GiB) on the chosen device is used; nothing else on the GPU is touched.
"""
from . import scoring as _SC
import time
import numpy as np
from .field import CI, PL, PW
from .pose import _U2, _V2, tangent_frame

CHN = [CI[k] for k in ('V', 'As', 'Aw', 'air', 'win', 'rskin')]
GIB = 1 << 30


class Backend:
    def __init__(self, name='auto', device=None, reserve_gib=6.0, verbose=False):
        self.name = name; self.torch = None
        if name in ('auto', 'torch'):
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
                elif name == 'torch':
                    raise RuntimeError('torch backend requested but CUDA is not available')
            except ImportError:
                if name == 'torch': raise
        if self.torch is not None:
            T = self.torch
            if device is None:
                free = [T.cuda.mem_get_info(i)[0] for i in range(T.cuda.device_count())]; device = int(np.argmax(free))
            self.dev = T.device(f'cuda:{device}'); free, total = T.cuda.mem_get_info(self.dev)
            self.budget = free - reserve_gib * GIB
            if self.budget < 1 * GIB: raise RuntimeError(f'GPU {device}: only {free / GIB:.1f} GiB free; need > {reserve_gib + 1:.0f} GiB')
            self.name = 'torch'; self.info = dict(device=str(self.dev), free_gib=free / GIB, budget_gib=self.budget / GIB)
        else:
            self.name = 'numpy'; self.budget = 1.0 * GIB; self.info = dict(device='cpu')
        if verbose: print('batch backend', self.name, self.info)

    # array helpers
    def arr(self, x, dtype=np.float32):
        if self.torch is None: return np.asarray(x, dtype)
        T = self.torch; td = {np.float32: T.float32, np.float64: T.float64, np.int64: T.int64}[dtype]
        return T.as_tensor(np.asarray(x, dtype), device=self.dev, dtype=td)

    def np(self, x):
        return x if self.torch is None else x.detach().cpu().numpy()


class _Tab:
    """one field's lookup table (6 channels) on the backend"""

    def __init__(self, F, be):
        self.F = F; self.tq = be.arr(F.tq); self.G = be.arr(F.Gf[:, CHN]); self.na, self.nb = F.na, F.nb
        self.a0, self.b0, self.dl, self.sg = F.a0, F.b0, F.delta, F.sg; self.has_window = F.has_window


def _score_chunk(be, tab, C, Bm, A, st):
    """C, Bm, A: (p, 3) contact, beam, azimuth on the backend; st: Settings -> dict of (p,) arrays"""
    sector, depth = st.sector_deg, st.depth_mm
    T = be.torch; xp = T if T is not None else np
    El = xp.cross(Bm, A, dim=1) if T is not None else np.cross(Bm, A)
    U = be.arr(_U2); V = be.arr(_V2)
    E = C[:, None, :] + U[None, :, None] * A[:, None, :] + V[None, :, None] * El[:, None, :]          # (p, n, 3)
    d = E - tab.tq; r = xp.sqrt((d * d).sum(-1)); r = xp.clip(r, 1e-9, None) if T is None else T.clamp(r, min=1e-9)
    asin = T.asin if T is not None else np.arcsin; atan2 = T.atan2 if T is not None else np.arctan2
    zr = d[..., 2] / r; zr = T.clamp(zr, -1, 1) if T is not None else np.clip(zr, -1, 1)
    fi = (atan2(d[..., 1], tab.sg * d[..., 0]) - tab.a0) / tab.dl; fj = (asin(zr) - tab.b0) / tab.dl
    inside = (fi >= 0) & (fi < tab.na - 1) & (fj >= 0) & (fj < tab.nb - 1)
    fi = xp.where(inside, fi, xp.zeros_like(fi)); fj = xp.where(inside, fj, xp.zeros_like(fj))
    if T is not None: i0 = fi.long(); j0 = fj.long()
    else: i0 = fi.astype(np.int64); j0 = fj.astype(np.int64)
    ti = fi - i0; tj = fj - j0; ins = inside.to(fi.dtype) if T is not None else inside.astype(fi.dtype)
    k = i0 * tab.nb + j0; nb = tab.nb
    S = tab.G[k] * ((1 - ti) * (1 - tj) * ins)[..., None]
    S = S + tab.G[k + nb] * (ti * (1 - tj) * ins)[..., None]
    S = S + tab.G[k + 1] * ((1 - ti) * tj * ins)[..., None]
    S = S + tab.G[k + nb + 1] * (ti * tj * ins)[..., None]
    w = S[..., 0]; valid = w > 0.5; vf = valid.to(fi.dtype) if T is not None else valid.astype(fi.dtype)
    ws = xp.where(valid, w, xp.ones_like(w)); nv = vf.sum(1)
    As = S[..., 1] / ws * vf; Aw = S[..., 2] / ws * vf
    if st.directivity:                                                                                   # see scoring.directivity
        cth = -(d * Bm[:, None, :]).sum(-1) / r; cth = T.clamp(cth, 0, 1) if T is not None else np.clip(cth, 0, 1)
        sth = xp.sqrt(1 - cth * cth); xk = float(np.pi * st.element_width_mm * tab.F.f0 / _SC.C0_MM_PER_S) * sth
        sinc = xp.where(xk > 1e-6, xp.sin(xk) / xp.where(xk > 1e-6, xk, xp.ones_like(xk)), xp.ones_like(xk))
        As = As * (cth * sinc) ** st.directivity_exponent
    Gc = 20 * xp.log10(As.sum(1) / xp.where(Aw.sum(1) > 0, Aw.sum(1), xp.ones_like(nv)) + 1e-30)
    air = (S[..., 3] / ws * vf).sum(1) / xp.where(nv > 0, nv, xp.ones_like(nv))
    win = (((S[..., 4] / ws) >= 0.5).to(fi.dtype) * vf if T is not None else ((S[..., 4] / ws) >= 0.5) * vf).sum(1) / xp.where(nv > 0, nv, xp.ones_like(nv))
    gap = r - S[..., 5] / ws
    big = 1e9
    gmax = xp.where(valid, gap, xp.full_like(gap, -big)).max(1); gmin = xp.where(valid, gap, xp.full_like(gap, big)).min(1)
    if T is not None: gmax, gmin = gmax.values if hasattr(gmax, 'values') else gmax, gmin.values if hasattr(gmin, 'values') else gmin
    rt = tab.tq[None, :] - C; dd = (rt * Bm).sum(1); az = (rt * A).sum(1); el = (rt * El).sum(1); tg = float(np.tan(np.radians(sector)))
    inv = (dd > 0) & (dd <= depth) & (xp.abs(az) <= PL / 2 + dd * tg) & (xp.abs(el) <= PW / 2 + dd * tg)
    excess = xp.maximum(xp.abs(az) - PL / 2 - xp.abs(dd) * tg, xp.abs(el) - PW / 2 - xp.abs(dd) * tg)
    return dict(Gc=Gc, cov=nv / E.shape[1], air=air, win=win, gap_range=gmax - gmin, in_view=inv, view_excess=excess)


def score_batch(be, tabs, C, Bm, A, settings=None):
    """per-target dict of numpy arrays for P poses (C, Bm, A numpy (P, 3))"""
    st = settings or _SC.DEFAULT
    P = len(C); per_pose = 8960 * (4 * 6 + 3 * 6 + 16) * 4 * 1.6         # bytes of temporaries per pose (gather, products, coords)
    chunk = int(max(1, min(P, be.budget // per_pose))) if be.torch is not None else 48
    out = [dict() for _ in tabs]
    for a in range(0, P, chunk):
        c = be.arr(C[a:a + chunk]); b = be.arr(Bm[a:a + chunk]); az = be.arr(A[a:a + chunk])
        for ti, tab in enumerate(tabs):
            r = _score_chunk(be, tab, c, b, az, st)
            for k, v in r.items(): out[ti].setdefault(k, []).append(be.np(v))
    return [{k: np.concatenate(v) for k, v in o.items()} for o in out]


def objective(res, tabs, tilt_mag, settings=None):
    """-min G_corr + the same penalties as reference._penalty (vectorised)"""
    st = settings or _SC.DEFAULT; cons = st.constraints; max_tilt = st.max_tilt_deg
    G = np.stack([r['Gc'] for r in res]); pen = np.zeros(G.shape[1])
    for r, tab in zip(res, tabs):
        pen += 100 * np.maximum(0, cons['coverage_min'] - r['cov']) + 1000 * np.maximum(0, r['air'] - cons['air_max'])
        pen += 10 * np.maximum(0, r['gap_range'] - cons['gap_max_mm'])
        if tab.has_window: pen += 100 * np.maximum(0, cons['window_frac_min'] - r['win'])
        if cons.get('in_view'): pen += np.where(r['in_view'], 0, 10 + 0.5 * np.maximum(r['view_excess'], 0))
    pen += 2 * np.maximum(0, tilt_mag - max_tilt)
    bad = ~np.isfinite(G).all(0) | (np.stack([r['cov'] for r in res]).min(0) < 0.05)
    return np.where(bad, 1e3, -G.min(0) + pen), G


def orient_batch(n, rot, te, tl):
    """vectorised pose.orient: n (P, 3), angles (P,) deg -> beam, azimuth (P, 3)"""
    z = np.array([0, 0, 1.0]); es = z - (n @ z)[:, None] * n; es /= np.linalg.norm(es, axis=1, keepdims=True); ea = np.cross(es, n)
    p = np.radians(rot)[:, None]; a0 = np.cos(p) * es + np.sin(p) * ea; b0 = -n; el0 = np.cross(b0, a0)
    t = np.radians(tl)[:, None]; b1 = np.cos(t) * b0 + np.sin(t) * a0; a1 = -np.sin(t) * b0 + np.cos(t) * a0
    e = np.radians(te)[:, None]; b2 = np.cos(e) * b1 + np.sin(e) * el0
    return b2 / np.linalg.norm(b2, axis=1, keepdims=True), a1 / np.linalg.norm(a1, axis=1, keepdims=True)


class _Contacts:
    """scalp contacts with their normals (CPU), memoised on a 0.05 mm grid"""

    def __init__(self, F0):
        self.F0 = F0; self.m = {}

    def get(self, pt):
        c = self.F0.project(np.asarray(pt, float), 'skin')[0]
        if not np.isfinite(c).all(): return None
        k = tuple(np.round(c / 0.05).astype(int))
        if k not in self.m:
            n = self.F0.normal_at(c, 'skin'); self.m[k] = None if n is None else (c, n)
        return self.m[k]


def search(fields, settings=None, backend='auto', starts=(), contact_spacing=2.0, rot_step=15.0, tilts=(-20, -10, 0, 10, 20),
           top_k=24, levels=3, verbose=False):
    """coarse-to-fine search. Coarse: contacts at the targets' window footprint centres (thinned to contact_spacing) and the
    starts, all rotations (rot_step) and tilt pairs (tilts x tilts). Fine: around the top_k distinct poses, contact shifts in the
    tangent plane, rotation and tilts, steps halved per level and iterated while improving.
    Returns (best params dict(contact_q, normal, rot, tilt_elev, tilt_lat), objective, stats)."""
    from scipy.spatial import cKDTree
    st = settings or _SC.DEFAULT; t0 = time.perf_counter()
    be = Backend(backend, verbose=verbose); tabs = [_Tab(F, be) for F in fields]; F0 = fields[0]; CT = _Contacts(F0)
    W = [F.win_centres for F in fields if len(F.win_centres)] + [np.array([F.own_best_window['center_q']]) for F in fields if F.own_best_window]
    W = np.vstack(W + [np.atleast_2d(s.contact) for s in starts]) if W or starts else np.zeros((0, 3))
    sel = []; taken = np.zeros(len(W), bool); tr = cKDTree(W)
    for i in range(len(W)):
        if not taken[i]: sel.append(i); taken[tr.query_ball_point(W[i], contact_spacing)] = True
    cl = [x for x in (CT.get(W[i]) for i in sel) if x is not None]
    R = np.arange(0, 180, rot_step); TT = np.array([(a, b) for a in tilts for b in tilts], float)
    nC, nR, nT = len(cl), len(R), len(TT)
    ci = np.repeat(np.arange(nC), nR * nT); ri = np.tile(np.repeat(np.arange(nR), nT), nC); tj = np.tile(np.arange(nT), nC * nR)
    Cc = np.array([c for c, _ in cl]); Nn = np.array([n for _, n in cl])
    params = np.c_[ci, R[ri], TT[tj]]                                                  # contact index, rot, te, tl
    contacts = list(cl); n_eval = 0

    def evaluate(params):
        nonlocal n_eval
        Cp = np.array([contacts[int(i)][0] for i in params[:, 0]]); Np = np.array([contacts[int(i)][1] for i in params[:, 0]])
        Bm, A = orient_batch(Np, params[:, 1], params[:, 2], params[:, 3])
        res = score_batch(be, tabs, Cp, Bm, A, st); n_eval += len(params)
        return objective(res, tabs, np.hypot(params[:, 2], params[:, 3]), st)

    J, _ = evaluate(params)
    if verbose: print(f'coarse: {nC} contacts x {nR} rotations x {nT} tilts = {len(params)} poses, best {-J.min():.3f} ({time.perf_counter() - t0:.1f} s)')
    steps = [(1.0, rot_step / 2, 5.0)]
    for _ in range(levels - 1): s = steps[-1]; steps.append((s[0] / 2, s[1] / 2, s[2] / 2))
    best_J = J; best_P = params
    for s_c, s_r, s_t in steps:
        for it in range(4):
            order = np.argsort(best_J); seeds = []
            for i in order:                                   # distinct seeds: different contact or orientation
                p = best_P[i]
                if any(int(p[0]) == int(q[0]) and np.abs(p[1:] - q[1:]).max() < 1e-6 for q in seeds): continue
                seeds.append(p)
                if len(seeds) == top_k: break
            new = []
            for p in seeds:
                c, n = contacts[int(p[0])]; es, ea = tangent_frame(n); ph = np.radians(p[1]); a0 = np.cos(ph) * es + np.sin(ph) * ea; e0 = np.cross(-n, a0)
                for du in (-s_c, 0, s_c):
                    for dv in (-s_c, 0, s_c):
                        if du == 0 and dv == 0: k = int(p[0])
                        else:
                            x = CT.get(c + du * a0 + dv * e0)
                            if x is None: continue
                            contacts.append(x); k = len(contacts) - 1
                        for dr in (-s_r, 0, s_r):
                            for de in (-s_t, 0, s_t):
                                for dl in (-s_t, 0, s_t):
                                    new.append((k, p[1] + dr, p[2] + de, p[3] + dl))
            new = np.array(new); Jn, _ = evaluate(new)
            allJ = np.r_[best_J, Jn]; allP = np.vstack([best_P, new]); keep = np.argsort(allJ)[:max(top_k * 8, 200)]
            improved = allJ[keep[0]] < best_J.min() - 1e-4
            best_J, best_P = allJ[keep], allP[keep]
            if verbose: print(f'  level steps ({s_c} mm, {s_r} deg, {s_t} deg) iter {it}: {len(new)} poses, best {-best_J[0]:.3f}')
            if not improved: break
    b = best_P[0]; c, n = contacts[int(b[0])]
    del tabs
    if be.torch is not None: be.torch.cuda.empty_cache()                 # hand the cached GPU memory back
    stats = dict(backend=be.name, device=be.info, n_poses=n_eval, seconds=time.perf_counter() - t0, n_coarse_contacts=nC)
    return dict(contact_q=c, normal=n, rot=float(b[1]), tilt_elev=float(b[2]), tilt_lat=float(b[3])), float(best_J[0]), stats
