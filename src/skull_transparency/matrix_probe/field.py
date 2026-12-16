"""TargetField: one target's skin / skull maps on an angular ray lattice centred on the target, with bilinear lookup by direction.

A point X (q frame, mm) lies on the lattice ray (alpha, beta) of d = (X - target)/|X - target|, with
d = (s cos(beta) cos(alpha), cos(beta) sin(alpha), sin(beta)), s = -1 left / +1 right, so alpha = atan2(d_y, s d_x),
beta = asin(d_z). Every per-ray quantity of the maps is looked up on that ray.

Storage ("field file", one npz per design / side / target / band, inside a data pack): the lattice cropped to the region of
the feasible footprints of the target plus a margin, float16 values, booleans for the flags.

Arrays of a field file (lattice shape (na, nb)):
  meta         JSON string: format, design, side, target, band (MHz), amp_scale, rskin_offset_mm, rskull_offset_mm, has_window,
               has_onset, best_Gc, own_best_window
  alpha, beta  lattice angles (rad);  target_q  target position (mm)
  V, Vsk       valid ray on the scalp / on the outer-skull surface
  As, Aw       amplitude at the scalp through the skull / in water, divided by amp_scale
  Dp           delay through the skull minus water (ns), band phase delay;  dDon  onset delay minus Dp (ns)
  amb, air     flags: multiple arrivals, air on the ray;  win  ray under a window footprint
  rskin, rskull  radius of the scalp / outer-skull surface from the target, minus the offsets (mm)
  thick, inc   skull thickness (mm), incidence angle (deg);  win_centres  centres of the window footprints (mm)
"""
import os, json, glob
import numpy as np

FORMAT = 'matrix-probe-field/4'                # /4: onset delay channel, stored as dDon = Don - Dp (older files load with Don = Dp)
PL, PW = 140 * 0.208, 64 * 0.208

# channels of the in-memory lookup table; value channels are premultiplied by the validity channel 'V'
CH = ('V', 'As', 'Aw', 'Dp', 'amb', 'air', 'win', 'rskin', 'thick', 'inc', 'Don', 'Vsk', 'rskull')
CI = {k: i for i, k in enumerate(CH)}
SCORE_CH = list(range(CI['Don'] + 1))       # channels the scoring needs


def _side(side):
    s = str(side).lower()
    if s in ('l', 'left'): return 'left'
    if s in ('r', 'right'): return 'right'
    raise ValueError(f'side {side!r}')


def field_name(design, side, target, band):
    return f'{design}_{_side(side)}_{target}_f{float(band):g}.npz'


# ------------------------------------------------------------------ the field
class TargetField:
    """Lattice lookup tables of one target / design / band. Attributes: target, side, design, band, f0 (Hz), tq (q mm),
    best_Gc and own_best_window (best untilted window footprint), win_centres (window footprint centres)."""

    def __init__(self, d, path=None):
        meta = json.loads(str(d['meta'])); self.meta = meta; self.path = path
        self.design, self.side, self.target, self.band = meta['design'], meta['side'], meta['target'], meta['band']
        self.f0 = self.band * 1e6; self.best_Gc = meta.get('best_Gc'); self.own_best_window = meta.get('own_best_window') or {}
        self.has_window = bool(meta.get('has_window'))
        self.alpha = np.asarray(d['alpha'], float); self.beta = np.asarray(d['beta'], float)
        self.a0 = float(self.alpha[0]); self.b0 = float(self.beta[0]); self.delta = float(np.mean(np.diff(self.alpha)))
        self.tq = np.asarray(d['target_q'], float); self.sg = -1.0 if self.side == 'left' else 1.0
        V = np.asarray(d['V'], bool); Vsk = np.asarray(d['Vsk'], bool); self.na, self.nb = V.shape
        G = np.empty(V.shape + (len(CH),), np.float32); s = meta['amp_scale']
        G[..., CI['V']] = V; G[..., CI['As']] = d['As']; G[..., CI['As']] *= s; G[..., CI['Aw']] = d['Aw']; G[..., CI['Aw']] *= s
        G[..., CI['Dp']] = d['Dp']
        self.has_onset = 'dDon' in d and bool(meta.get('has_onset', False))  # older field files: no onset channel, Don = Dp
        G[..., CI['Don']] = d['Dp']
        if 'dDon' in d: G[..., CI['Don']] += d['dDon']
        for k in ('amb', 'air', 'win'): G[..., CI[k]] = d[k]
        G[..., CI['rskin']] = d['rskin']; G[..., CI['rskin']] += meta['rskin_offset_mm']; G[..., CI['rskin']] *= V
        G[..., CI['thick']] = d['thick']; G[..., CI['inc']] = d['inc']
        for k in ('As', 'Aw', 'Dp', 'Don', 'amb', 'air', 'win', 'thick', 'inc'): G[..., CI[k]] *= V   # zero at invalid rays: lookups are validity-weighted sums
        G[..., CI['Vsk']] = Vsk; G[..., CI['rskull']] = d['rskull']; G[..., CI['rskull']] += meta['rskull_offset_mm']; G[..., CI['rskull']] *= Vsk
        self.rskin = np.where(V, G[..., CI['rskin']], np.nan); self.rskull = np.where(Vsk, G[..., CI['rskull']], np.nan)
        ns = len(SCORE_CH)                                             # scoring table and the small skull-surface table
        self.Gf = np.ascontiguousarray(G[..., :ns].reshape(-1, ns)); self.Gsk = np.ascontiguousarray(G[..., ns:].reshape(-1, len(CH) - ns)); del G
        self.win_centres = np.asarray(d['win_centres'], float)

    def __repr__(self):
        return f'TargetField({self.design}, {self.side}, {self.target}, {self.band:g} MHz, best_Gc={self.best_Gc})'

    # ---- lattice coordinates
    def lattice_coords(self, X):
        """fractional lattice indices (fi, fj) and radius of points X (..., 3)"""
        d = np.asarray(X, float) - self.tq; r = np.sqrt((d * d).sum(-1)); r = np.maximum(r, 1e-9)
        be = np.arcsin(np.clip(d[..., 2] / r, -1, 1)); al = np.arctan2(d[..., 1], self.sg * d[..., 0])
        return (al - self.a0) / self.delta, (be - self.b0) / self.delta, r

    def direction(self, fi, fj):
        al = self.a0 + np.asarray(fi, float) * self.delta; be = self.b0 + np.asarray(fj, float) * self.delta
        return np.stack(np.broadcast_arrays(self.sg * np.cos(be) * np.cos(al), np.cos(be) * np.sin(al), np.sin(be)), -1)

    def lookup(self, X, channels=None, skull=False):
        """bilinear lookup on the lattice ray through each point X (N, 3). Returns (S (N, C) float32, w (N,), r (N,)):
        S = validity-weighted sums of the requested channels (divide by w for averages), w = valid weight in [0, 1] (channel 0
        must be first when channels are given). skull=True reads the outer-skull table (channels 0: valid, 1: radius)."""
        fi, fj, r = self.lattice_coords(X)
        inside = (fi >= 0) & (fi < self.na - 1) & (fj >= 0) & (fj < self.nb - 1)
        if not inside.all():
            fi = np.where(inside, fi, 0.0); fj = np.where(inside, fj, 0.0)
        i0 = fi.astype(np.int64); j0 = fj.astype(np.int64)            # fi, fj >= 0 here, so truncation = floor
        ti = (fi - i0).astype(np.float32); tj = (fj - j0).astype(np.float32)
        if not inside.all(): ins = inside.astype(np.float32); ti0 = (1 - ti) * ins; ti1 = ti * ins
        else: ti0 = 1 - ti; ti1 = ti
        k = i0 * self.nb + j0; nb = self.nb; n = len(k)
        K = np.concatenate([k, k + nb, k + 1, k + nb + 1])
        W = np.concatenate([ti0 * (1 - tj), ti1 * (1 - tj), ti0 * tj, ti1 * tj])
        G4 = np.take(self.Gsk if skull else self.Gf, K, axis=0)
        if channels is not None: G4 = G4[:, channels]
        G4 *= W[:, None]
        S = G4[:n] + G4[n:2 * n]; S += G4[2 * n:3 * n]; S += G4[3 * n:]
        return S, S[:, 0], r

    def radius(self, X, surface='skin'):
        """radius of the scalp ('skin': the skin recorder surface, 2 voxels outside the CT skin) or of the outer-skull standoff
        surface ('skull': 4 voxels outside the outer table) along the ray through X; NaN off the map"""
        X = np.atleast_2d(np.asarray(X, float))
        S, w, r = self.lookup(X, [CI['V'], CI['rskin']]) if surface == 'skin' else self.lookup(X, None, skull=True)
        return np.where(w > 0.5, S[:, 1] / np.maximum(w, 1e-9), np.nan), r

    def project(self, X, surface='skin'):
        """radial projection of points onto the scalp / skull surface (along the ray from the target)"""
        X = np.atleast_2d(np.asarray(X, float)); rs, r = self.radius(X, surface)
        return self.tq + (X - self.tq) * (rs / r)[:, None]

    def surface_points(self, surface='skin', step=1):
        """(na, nb, 3) surface points of the lattice (NaN off the map), every step-th ray"""
        R = (self.rskin if surface == 'skin' else self.rskull)[::step, ::step]
        D = self.direction(np.arange(0, self.na, step)[:, None], np.arange(0, self.nb, step)[None, :])
        return self.tq + D * R[..., None]

    def normal_at(self, c, surface='skin', radius=10.0):
        """outward unit normal of a plane fit to the surface points within `radius` mm of c (the ball
        query is done on a lattice window, which holds every surface point within 10 mm of c on a star-shaped surface)"""
        R = self.rskin if surface == 'skin' else self.rskull
        c = np.asarray(c, float); fi, fj, r = self.lattice_coords(c)
        ang = np.arcsin(min(1.0, radius / max(r - radius, radius))) if r > radius else np.pi / 2
        kb = int(np.ceil(ang / self.delta)) + 2; cb = max(np.cos(self.b0 + fj * self.delta), 0.05); ka = int(np.ceil(kb / cb)) + 2
        st = max(1, int(0.2 / max(r * self.delta, 1e-6)))            # ~0.2 mm sampling is plenty for a 10 mm plane fit
        i = int(round(float(fi))); j = int(round(float(fj)))
        ii = np.arange(max(0, i - ka), min(self.na, i + ka + 1), st); jj = np.arange(max(0, j - kb), min(self.nb, j + kb + 1), st)
        if not len(ii) or not len(jj): return None
        sub = (self.tq + self.direction(ii[:, None], jj[None, :]) * R[np.ix_(ii, jj)][..., None]).reshape(-1, 3)
        sub = sub[np.isfinite(sub).all(1)]; sub = sub[((sub - c) ** 2).sum(1) <= radius ** 2]
        if len(sub) < max(10, 50 // st ** 2): return None
        Xc = sub - sub.mean(0); n = np.linalg.svd(Xc, full_matrices=False)[2][2]
        return n * np.sign(np.dot(n, c - self.tq))


# ------------------------------------------------------------------ loading
_MEM = {}


def _find(root, name):
    for p in (os.path.join(root, 'fields', name), os.path.join(root, name)):
        if os.path.exists(p): return p
    hits = sorted(glob.glob(os.path.join(root, '*', 'fields', name)))
    return hits[0] if hits else None


def load_target(design, side, target, band=1.5, data=None):
    """Load one target's field from a data pack. design: the name of the simulation design the field was computed with (a
    design 'x' falls back to the target's own small-box design 'xs'); side 'left'/'right'/'L'/'R'; band in MHz.
    data: the pack root, or a folder holding several packs. Loaded fields are memoised in the process."""
    from . import frames
    if not data: raise ValueError('load_target needs the data pack root (data=...)')
    side = _side(side)
    designs = [design] if design.endswith('s') else [design, design + 's']
    for dz in designs:
        p = _find(data, field_name(dz, side, target, band))
        if p:
            frames.use_root(os.path.dirname(os.path.dirname(p)) if os.path.basename(os.path.dirname(p)) == 'fields' else os.path.dirname(p))
            if p not in _MEM:
                with np.load(p, allow_pickle=False) as z: d = {k: z[k] for k in z.files}
                fmt = json.loads(str(d['meta'])).get('format')
                if fmt != FORMAT: raise ValueError(f'{p}: field format {fmt!r}, this module reads {FORMAT!r}')
                _MEM[p] = TargetField(d, p)
            return _MEM[p]
    raise FileNotFoundError(f'{field_name(design, side, target, band)} not found under data root {data}')


def available(data, design=None, band=None):
    """(design, side, target, band) tuples available in the data root"""
    import re
    out = []
    files = glob.glob(os.path.join(data, 'fields', '*.npz')) + glob.glob(os.path.join(data, '*', 'fields', '*.npz'))
    for p in sorted(set(files)):
        mm = re.match(r'([^_]+)_(left|right)_(.+)_f([0-9.]+)\.npz$', os.path.basename(p))
        if mm: out.append((mm.group(1), mm.group(2), mm.group(3), float(mm.group(4))))
    return [o for o in out if (design is None or o[0] == design) and (band is None or abs(o[3] - band) < 1e-6)]
