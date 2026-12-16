"""Multi-target reference pose (max-min G_corr under the constraints), single-target optimum, and the pose library of a pack."""
import os, json, glob
import numpy as np
from .field import load_target, _side, PL, PW
from .pose import Pose, seat, orient, tangent_frame
from .scoring import score, Settings, DEFAULT


# ------------------------------------------------------------------ pose library
def library(side, band=None, data=None):
    """poses stored in the pack (poses.json): list of dict(id, label, source, targets, band, contact / beam / azimuth in ACPC)"""
    side = _side(side); L = []
    if not data: return L
    for p in [os.path.join(data, 'poses.json')] + sorted(glob.glob(os.path.join(data, '*', 'poses.json'))):
        if os.path.exists(p):
            d = json.load(open(p))
            if d.get('side') == side: L += d['poses']
    if band is not None: L = [p for p in L if p.get('band') is None or abs(p['band'] - band) < 1e-6]
    return L


def library_pose(entry):
    return Pose.from_acpc(entry['contact'], entry['beam'], entry['azimuth'])


# ------------------------------------------------------------------ optimiser
def _penalty(sc, st, tilts):
    cons = st.constraints; max_tilt = st.max_tilt_deg; tg = np.tan(np.radians(st.sector_deg)); pen = 0.0
    for s in sc['per_target'].values():
        if not np.isfinite(s.get('Gc_dB', np.nan)): return 1e3
        pen += 100 * max(0.0, cons['coverage_min'] - s['coverage']) + 1000 * max(0.0, s['air_frac'] - cons['air_max'])
        pen += 10 * max(0.0, s['gap_range_mm'] - cons['gap_max_mm'])
        wf = s.get('window_frac', np.nan)
        if np.isfinite(wf): pen += 100 * max(0.0, cons['window_frac_min'] - wf)
        if cons.get('in_view') and not s['in_view']: pen += 10 + 0.5 * max(abs(s['az_mm']) - PL / 2 - abs(s['depth_mm']) * tg, abs(s['el_mm']) - PW / 2 - abs(s['depth_mm']) * tg, 0)
    pen += 2 * max(0.0, np.hypot(*tilts) - max_tilt)
    return pen


class _Problem:
    """x = (du, dv, rot, tilt_elev, tilt_lat): du, dv in mm on the tangent plane of the outer-skull surface at the start skull point
    (re-projected on the skull surface), the face seated on the scalp from that skull point."""

    def __init__(self, fields, s0, st):
        self.F = fields; self.F0 = fields[0]; self.s0 = s0; self.st = st
        n = self.F0.normal_at(s0, 'skull')
        if n is None: n = (s0 - self.F0.tq) / np.linalg.norm(s0 - self.F0.tq)
        self.e1, self.e2 = tangent_frame(n); self.cache = {}

    def pose(self, x):
        sp = self.s0 + x[0] * self.e1 + x[1] * self.e2
        return seat('skull', sp, x[2], x[3], x[4], self.F0)

    def f(self, x):
        k = tuple(np.round(x, 4))
        if k in self.cache: return self.cache[k][0]
        try:
            p = self.pose(x); sc = score(p, self.F, detail=False, settings=self.st)
            val = -sc['min_Gc_dB'] + _penalty(sc, self.st, (x[3], x[4])) if np.isfinite(sc['min_Gc_dB']) else 1e3
        except Exception:
            val, p, sc = 1e4, None, None
        self.cache[k] = (val, p, sc)
        return val


def _refine(fields, start_pose, st, maxfev, steps=(2.0, 2.0, 10.0, 5.0, 5.0)):
    from scipy.optimize import minimize
    from .pose import seat_params
    F0 = fields[0]
    s0 = F0.project(start_pose.contact, 'skull')[0]
    if not np.isfinite(s0).all(): return None
    n, rot, te, tl = seat_params(start_pose, F0)
    pr = _Problem(fields, s0, st); x0 = np.array([0.0, 0.0, rot, te, tl])
    sim = np.vstack([x0] + [x0 + np.eye(5)[i] * steps[i] for i in range(5)])
    minimize(pr.f, x0, method='Nelder-Mead', options=dict(initial_simplex=sim, maxfev=maxfev, xatol=0.05, fatol=0.005))
    best = min(pr.cache.values(), key=lambda t: t[0])
    return best


def _coarse(fields, st, n_keep=6, spacing=4.0):
    """untilted rotation scan at the window footprint centres of the targets (thinned), then a tilt scan at the best contacts"""
    from scipy.spatial import cKDTree
    W = np.vstack([F.win_centres for F in fields if len(F.win_centres)]) if any(len(F.win_centres) for F in fields) else None
    if W is None:
        W = np.array([F.own_best_window['center_q'] for F in fields if F.own_best_window])
    sel = []; taken = np.zeros(len(W), bool); tr = cKDTree(W)
    for i in np.random.default_rng(0).permutation(len(W)):
        if not taken[i]: sel.append(i); taken[tr.query_ball_point(W[i], spacing)] = True
    res = []
    for i in sel:
        for rot in range(0, 180, 15):
            try: p = seat('scalp', W[i], rot, 0, 0, fields[0]); sc = score(p, fields, detail=False, settings=st)
            except Exception: continue
            if np.isfinite(sc['min_Gc_dB']): res.append((-sc['min_Gc_dB'] + _penalty(sc, st, (0, 0)), p))
    res.sort(key=lambda t: t[0]); out = [r[1] for r in res[:n_keep]]
    for p0 in list(out[:3]):
        for te in (-15, 0, 15):
            for tl in (-15, 0, 15):
                if te == 0 and tl == 0: continue
                p = seat('scalp', p0.contact, p0.rot_deg, te, tl, fields[0]); sc = score(p, fields, detail=False, settings=st)
                if np.isfinite(sc['min_Gc_dB']): res.append((-sc['min_Gc_dB'] + _penalty(sc, st, (te, tl)), p))
    res.sort(key=lambda t: t[0])
    return [r[1] for r in res[:n_keep]]


def reference(side, targets, band=1.5, design=None, data=None, constraints=None, max_tilt=None, maxfev=250, n_starts=4, starts=None, verbose=False,
              method='nm', backend='auto', polish=False, settings=None, fields=None):
    """Multi-target optimum: maximise min_t G_corr subject to the constraints of the settings (defaults: coverage >= 0.97,
    air <= 2 %, face-to-scalp gap range <= 5 mm, all targets in view and window_frac >= 0.9 for every target).
    fields: the TargetFields of `targets`, in the same order, when they are already loaded (then `data` is only used for the
    pose library and the settings, and may be None).
    settings: a Settings; None reads the pack's scoring.json (the defaults when it has none). `constraints` (dict) and `max_tilt`
    replace individual values of it.
    method='nm': starts are the pose library entries for exactly this target set and band (ids starting with 'pose_opt'), the
    targets' own-best windows, else a coarse search; each start is refined by Nelder-Mead over the skull-surface contact
    (2 axes), rotation and the two tilts. method='batch': coarse-to-fine batched search (batch.search).
    Returns (Pose, score) with the full per-target score (delay maps included); score['reference'] records the starts and
    whether all constraints are met."""
    from dataclasses import replace
    side = _side(side); design = design or ('f2' if abs(band - 2.0) < 1e-6 else 'f1p5')
    st = (settings if settings is not None else (Settings.from_pack(data) if data else DEFAULT)).with_constraints(constraints)
    if max_tilt is not None: st = replace(st, max_tilt_deg=float(max_tilt))
    cons = st.constraints
    fields = list(fields) if fields is not None else [load_target(design, side, t, band, data) for t in targets]
    if [F.target for F in fields] != list(targets): raise ValueError('fields do not match targets')
    if method == 'batch':
        return _reference_batch(fields, targets, band, design, st, backend, polish, maxfev, starts, verbose)
    cand = list(starts or [])
    lib = [e for e in library(side, band, data) if e.get('targets') and set(e['targets']) == set(targets) and e['id'].startswith('pose_opt')]
    cand += [library_pose(e) for e in lib[:n_starts]]
    src = 'pose_opt' if lib else 'coarse search'
    if not lib:
        cand += _coarse(fields, st, n_keep=n_starts)
    for F in fields:                                               # own-best windows as extra starts
        b = F.own_best_window
        if b: cand.append(seat('scalp', b['center_q'], b['psi_deg'], 0, 0, fields[0]))
    results = []
    for p0 in cand:
        sc0 = score(p0, fields, detail=False, settings=st); v0 = -sc0['min_Gc_dB'] + _penalty(sc0, st, (0, 0)) if np.isfinite(sc0['min_Gc_dB']) else 1e3
        results.append((v0, p0, sc0))
        try:
            r = _refine(fields, p0, st, maxfev)
        except Exception as e:
            r = None
            if verbose: print('refine failed', e)
        if r is not None and r[1] is not None: results.append(r)
        if verbose: print('start', round(-sc0['min_Gc_dB'], 2), '->', None if r is None else round(r[0], 3))
    results.sort(key=lambda t: t[0])
    v, p, _ = results[0]; sc = score(p, fields, settings=st); p.meta['source'] = f'{src} start, Nelder-Mead refined'
    sc['reference'] = dict(start_source=src, n_starts=len(cand), objective=float(v), feasible=sc['feasible'], targets=list(targets), band=band,
                           design=design, constraints=cons, starts_pose_opt=[e['id'] for e in lib[:n_starts]])
    return p, sc


def _reference_batch(fields, targets, band, design, st, backend, polish, maxfev, starts, verbose):
    """coarse-to-fine batched search (batch.search; torch on a GPU or numpy), optionally polished by Nelder-Mead"""
    from . import batch
    cons = st.constraints
    b, J, stats = batch.search(fields, st, backend=backend, starts=list(starts or []), verbose=verbose)
    beam, a = orient(b['normal'], b['rot'], b['tilt_elev'], b['tilt_lat'])
    p = Pose(b['contact_q'], beam, a, surface='scalp', normal=b['normal'], rot_deg=b['rot'], tilt_elev_deg=b['tilt_elev'], tilt_lat_deg=b['tilt_lat'])
    if polish:
        r = _refine(fields, p, st, maxfev, steps=(0.5, 0.5, 2.0, 1.0, 1.0))
        if r is not None and r[1] is not None and r[0] < J: p, J = r[1], r[0]
    sc = score(p, fields, settings=st); p.meta['source'] = f"batched coarse-to-fine search ({stats['backend']})" + (' + Nelder-Mead polish' if polish else '')
    sc['reference'] = dict(start_source='batch', objective=float(J), feasible=sc['feasible'], targets=list(targets), band=band, design=design,
                           constraints=cons, search=stats)
    return p, sc


def own_best(target, band=1.5, design=None, data=None, side=None, **kw):
    """single-target optimum (reference with one target). target: a target name (with side=) or a TargetField (its side, band
    and design are used). Returns (Pose, score)."""
    from .field import TargetField
    if isinstance(target, TargetField):
        F = target; band = F.band; design = design or (F.design[:-1] if F.design.endswith('s') else F.design); side = F.side; target = F.target
        if data is None and F.path and os.path.basename(os.path.dirname(F.path)) == 'fields': data = os.path.dirname(os.path.dirname(F.path))
    elif side is None:
        raise ValueError('own_best needs side= when the target is given by name')
    return reference(side, [target], band, design, data, **kw)
