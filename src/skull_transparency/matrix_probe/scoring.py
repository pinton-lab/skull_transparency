"""Per-element pose scoring of a matrix probe on the lattice lookup of a TargetField (no KD-tree).

All scoring options are held in a `Settings` object, so that a data pack and its settings give the same score wherever they
are evaluated. `Settings.from_pack(root)` reads them from the pack's scoring.json."""
import os, json
from dataclasses import dataclass, asdict, replace
import numpy as np
from .field import CI, PL, PW
from .pose import _U2, _V2, PITCH

C0_MM_PER_S = 1.540e6                     # water sound speed, mm/s
C0_MM_NS = 1.540e-3                       # mm/ns
NE = (140, 64)
REL_DB, FLOOR_DB = -30.0, -40.0           # reliable: >= -30 dB re the face maximum of As; weak -30 to -40 dB; very weak < -40 dB
CONSTRAINTS = dict(coverage_min=0.97, air_max=0.02, gap_max_mm=5.0, window_frac_min=0.9, in_view=True)
SETTINGS_FORMAT = 'matrix-probe-scoring/1'
OUTLIER_NS = 10000.0                     # a skull-minus-water delay this far from the face median is not physical (the phase was not unwrapped on that ray)


@dataclass(frozen=True)
class Settings:
    """Scoring options.

    directivity          weight each element's skull amplitude As by its one-way directivity towards the target,
                         D = cos(th) sinc(k w sin(th) / 2), th = angle between the beam and the element-to-target line (soft
                         baffle, geometric, refraction ignored). The water reference Aw is not weighted, so G_corr then includes
                         the cost of steering off the beam axis.
    directivity_exponent power applied to D (2 doubles the penalty in dB).
    element_width_mm     element width w of the directivity model.
    sector_deg, depth_mm in-view test: the target lies within depth_mm along the beam and inside the face outline widened by
                         sector_deg on each side. sector_deg = 0 requires the target under the probe footprint (straight prism).
    coverage_min, air_max, gap_max_mm, window_frac_min, in_view
                         feasibility constraints (see `check`).
    rel_dB, floor_dB     reliability thresholds of the delay map, re the face maximum of As.
    max_tilt_deg         largest tilt from the scalp normal allowed in the pose search."""
    directivity: bool = False
    directivity_exponent: float = 1.0
    element_width_mm: float = PITCH
    sector_deg: float = 20.0
    depth_mm: float = 80.0
    coverage_min: float = CONSTRAINTS['coverage_min']
    air_max: float = CONSTRAINTS['air_max']
    gap_max_mm: float = CONSTRAINTS['gap_max_mm']
    window_frac_min: float = CONSTRAINTS['window_frac_min']
    in_view: bool = True
    rel_dB: float = REL_DB
    floor_dB: float = FLOOR_DB
    max_tilt_deg: float = 30.0

    @property
    def constraints(self):
        return dict(coverage_min=self.coverage_min, air_max=self.air_max, gap_max_mm=self.gap_max_mm,
                    window_frac_min=self.window_frac_min, in_view=self.in_view)

    def with_constraints(self, cons=None):
        """copy with the constraint fields replaced from a dict (None: unchanged)"""
        if not cons: return self
        unknown = [k for k in cons if k not in CONSTRAINTS]
        if unknown: raise ValueError(f'unknown constraints {unknown} (known: {sorted(CONSTRAINTS)})')
        return replace(self, **cons)

    def to_dict(self):
        return dict(format=SETTINGS_FORMAT, **asdict(self))

    @classmethod
    def from_dict(cls, d):
        fmt = d.get('format', SETTINGS_FORMAT)
        if fmt != SETTINGS_FORMAT: raise ValueError(f'unknown scoring settings format {fmt!r} (this module reads {SETTINGS_FORMAT!r})')
        known = cls.__dataclass_fields__
        unknown = [k for k in d if k not in known and k != 'format']
        if unknown: raise ValueError(f'unknown scoring settings {unknown}')
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path):
        with open(path, 'w') as f: json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def from_pack(cls, root):
        """settings of a data pack (scoring.json in the pack root); the defaults when the pack has none"""
        p = os.path.join(root, 'scoring.json')
        return cls.from_dict(json.load(open(p))) if os.path.exists(p) else cls()


DEFAULT = Settings()


def directivity(cos_th, f0_hz, w_mm=PITCH, exponent=1.0):
    """one-way directivity of a soft-baffled element of width w_mm at angle th from its normal, raised to `exponent`"""
    c = np.clip(cos_th, 0.0, 1.0); s = np.sqrt(1 - c * c); x = np.pi * w_mm * f0_hz / C0_MM_PER_S * s
    return (c * np.sinc(x / np.pi)) ** exponent


# ---- coherence-length geometry (C1 over element pairs, bins of 0.52 mm to 14 mm, 1/e crossing)
_BIN, _RMAX = 0.52, 14.0
_SH = (210, 128)                          # >= 140 + 67 and 64 + 63: no wrap-around for lags up to 14 mm
_ki = np.fft.fftfreq(_SH[0], 1.0 / _SH[0]); _kj = np.fft.fftfreq(_SH[1], 1.0 / _SH[1])
_RL = PITCH * np.hypot(_ki[:, None], _kj[None, :])
_EDGES = np.arange(0.0, _RMAX + 1e-6, _BIN); _DM = 0.5 * (_EDGES[:-1] + _EDGES[1:])
_LSEL = np.flatnonzero(((_RL > 0) & (_RL <= _RMAX)).ravel())
_LBIN = np.clip(np.digitize(_RL.ravel()[_LSEL], _EDGES) - 1, 0, len(_DM) - 1)


def _rfft2(x):
    try:
        import scipy.fft as sf; return sf.rfft2(x, s=_SH, workers=1)
    except Exception:
        return np.fft.rfft2(x, s=_SH)


def _irfft2(X):
    try:
        import scipy.fft as sf; return sf.irfft2(X, s=_SH, workers=1)
    except Exception:
        return np.fft.irfft2(X, s=_SH)


_AM_FULL = None


def coherence(res, good):
    """C1(d) of the residual delay map (140 x 64, mask good) over all element pairs, and the 1/e length: the first bin midpoint
    with C1 < 1/e and a linear interpolation between bin midpoints"""
    x = np.where(good, res - res[good].mean(), 0.0)
    sig2 = float((x[good] ** 2).mean())
    if sig2 <= 0 or good.sum() < 10: return np.nan, np.nan, None
    global _AM_FULL
    if _AM_FULL is None: _AM_FULL = _irfft2(np.abs(_rfft2(np.ones(NE))) ** 2).ravel()[_LSEL]
    Ax = _irfft2(np.abs(_rfft2(x)) ** 2).ravel()[_LSEL]
    Am = _AM_FULL if good.all() else _irfft2(np.abs(_rfft2(good.astype(float))) ** 2).ravel()[_LSEL]
    num = np.bincount(_LBIN, Ax, len(_DM)); den = np.bincount(_LBIN, Am, len(_DM))
    C1 = np.where(den > 0.5, num / np.maximum(den, 1.0), np.nan) / sig2
    b = np.flatnonzero(np.isfinite(C1) & (C1 < np.exp(-1)))
    if not b.size: return np.nan, np.nan, C1
    k = b[0]; L = float(_DM[k])
    if k > 0 and np.isfinite(C1[k - 1]):
        y0, y1 = C1[k - 1], C1[k]; Li = float(_DM[k - 1] + (y0 - np.exp(-1)) / (y0 - y1) * _BIN)
    else: Li = L
    return L, Li, C1


def _plane(u, v, y, w):
    """weighted least-squares plane y ~ p0 + p1 u + p2 v"""
    A = np.stack([np.ones_like(u), u, v], 1); Aw = A * w[:, None]
    return np.linalg.solve(A.T @ Aw + 1e-12 * np.eye(3), Aw.T @ y)


def _coh(A, dt_ns, f0_GHz):
    """|sum A exp(-i 2 pi f dt)|, phase reduced mod 2 pi in float64 then cos / sin in float32"""
    ph = np.mod(2 * np.pi * f0_GHz * dt_ns, 2 * np.pi).astype(np.float32); A32 = A.astype(np.float32)
    return float(np.hypot(np.dot(A32, np.cos(ph), ), np.dot(A32, np.sin(ph))))


def _query_points(pose, F, X, projection):
    """points whose lattice ray gives each element's value: the element itself ('ray': the straight path target -> element, i.e.
    the skin point seen by the element along the ray in water), or ('normal') the skin point whose orthogonal
    projection on the face plane is the element"""
    if projection == 'ray': return X
    beam = pose.beam; c = pose.contact; Q = X.copy()
    for _ in range(6):
        S, w, r = F.lookup(Q, [0, CI['rskin']]); rs = np.where(S[:, 0] > 1e-6, S[:, 1] / np.maximum(S[:, 0], 1e-9), r)
        s = F.tq + (Q - F.tq) * (rs / r)[:, None]
        sp = s - ((s - c) @ beam)[:, None] * beam                    # in-plane position of the skin point
        dlt = X - sp; Q = s + dlt
        if np.abs(dlt).max() < 1e-3: break
    return Q


def score_target(pose, F, X=None, projection='ray', detail=True, settings=None):
    """score of one pose against one TargetField (see `score`)"""
    st = settings or DEFAULT; sector, depth = st.sector_deg, st.depth_mm
    X = pose.element_positions() if X is None else X
    Q = _query_points(pose, F, X, projection)
    S, w, r = F.lookup(Q)
    valid = w > 0.5
    V = S[valid] / w[valid, None]                                      # (n_valid, channels) averages
    beam, a = pose.beam, pose.azimuth; b = np.cross(beam, a); c = pose.contact
    rt = F.tq - c; d_ = float(rt @ beam); az = float(rt @ a); el = float(rt @ b); tg = np.tan(np.radians(sector))
    out = dict(target=F.target, depth_mm=d_, az_mm=az, el_mm=el,
               in_view=bool(0 < d_ <= depth and abs(az) <= PL / 2 + d_ * tg and abs(el) <= PW / 2 + d_ * tg),
               in_prism=bool(0 < d_ <= depth and abs(az) <= PL / 2 and abs(el) <= PW / 2),
               steer_deg=float(np.degrees(np.arccos(np.clip(rt @ beam / np.linalg.norm(rt), -1, 1)))),
               off_axis_mm=float(np.linalg.norm(rt - d_ * beam)), coverage=float(valid.mean()))
    nv = int(valid.sum())
    def empty():
        return dict(out, Gc_dB=np.nan, Gu_dB=np.nan, Gu_plane_dB=np.nan, gap_max_mm=np.nan, gap_mean_mm=np.nan, gap_min_mm=np.nan, gap_range_mm=np.nan,
                    air_frac=np.nan, window_frac=np.nan, delay_map=np.full(NE, np.nan, np.float32) if detail else None)
    if nv < 50: return empty()
    As = V[:, CI['As']].astype(np.float64); Aw = V[:, CI['Aw']].astype(np.float64); Dp = V[:, CI['Dp']].astype(np.float64)
    if st.directivity:
        rt_e = F.tq - X[valid]
        As = As * directivity((rt_e @ beam) / np.linalg.norm(rt_e, axis=1), F.f0, st.element_width_mm, st.directivity_exponent)
    if not As.sum() > 0: return empty()                                # e.g. a beam pointing away from the target
    u = _U2[valid]; vv = _V2[valid]; sAw = Aw.sum(); f0 = F.f0 * 1e-9
    Gc = 20 * np.log10(As.sum() / sAw)
    Gu = 20 * np.log10(_coh(As, Dp - np.average(Dp, weights=As), f0) / sAw)
    pl = _plane(u, vv, Dp, As)
    Gup = 20 * np.log10(_coh(As, Dp - (pl[0] + pl[1] * u + pl[2] * vv), f0) / sAw)
    if projection == 'ray':
        gap = r[valid] - V[:, CI['rskin']]                         # radial distance from the scalp to the element along its ray
    else:
        Sk = F.tq + (Q[valid] - F.tq) * (V[:, CI['rskin']] / r[valid])[:, None]; gap = (X[valid] - Sk) @ beam   # along the beam
    bg = getattr(F, 'best_Gc', None); bg = float(bg) if bg is not None else np.nan        # best untilted window footprint stored with the field
    out.update(Gc_dB=float(Gc), Gu_dB=float(Gu), Gu_plane_dB=float(Gup), n_elements=nv, best_Gc_dB=bg, dGbest_dB=float(Gc - bg),
               gap_max_mm=float(gap.max()), gap_mean_mm=float(gap.mean()), gap_min_mm=float(gap.min()), gap_range_mm=float(gap.max() - gap.min()),
               air_frac=float(V[:, CI['air']].mean()),
               window_frac=(float((V[:, CI['win']] >= 0.5).mean()) if F.has_window else np.nan),
               thick_mm=float(V[:, CI['thick']].mean()), inc_deg=float(V[:, CI['inc']].mean()))
    if detail:
        out.update(aberration(F, V, valid, As, Aw, Dp, u, vv, f0, sAw, Gc, st.rel_dB, st.floor_dB))
    return out


def aberration(F, V, valid, As, Aw, Dp, u, vv, f0, sAw, Gc, rel_dB=REL_DB, floor_dB=FLOOR_DB):
    """Delay map and aberration numbers over the face, per element. Every covered element gets a delay. Reliable elements (As >= rel_dB re the face maximum of As and ambiguous
    weight < 0.5) keep the band phase delay Dp; flagged ones use the onset delay Don: 2 multiple arrivals (ambiguous, not weak),
    3 weak (rel_dB to floor_dB), 4 very weak (< floor_dB). The plane is fitted with weights As over the reliable elements and
    removed from every element; tau is centred on the As-weighted mean over the reliable elements.
    An element whose delay is more than OUTLIER_NS from the median of the face is given no delay (NaN in the delay map, flag 0)
    and is left out of the plane fit and of the statistics; it counts in G_st with the plane alone.
    G_st = 20 log10(|sum As exp(-i 2 pi f0 tau)| / sum Aw) over all elements, dG_st = G_corr - G_st."""
    n_all = NE[0] * NE[1]; vidx = np.flatnonzero(valid)
    Don = V[:, CI['Don']].astype(np.float64); amb = V[:, CI['amb']]
    amax = As.max()
    weak = As < 10 ** (rel_dB / 20) * amax; vweak = As < 10 ** (floor_dB / 20) * amax; ambc = (amb >= 0.5) & ~weak; rel = ~weak & ~ambc
    dly = np.where(rel, Dp, Don)
    flag = np.where(vweak, 4, np.where(weak, 3, np.where(ambc, 2, 1))).astype(np.int8)
    out = np.abs(dly - np.median(dly[~weak])) > OUTLIER_NS
    rel = rel & ~out; flag[out] = 0
    fmap = np.zeros(n_all, np.int8); fmap[vidx] = flag
    # cross-check with the simpler convention: elements above -30 dB re water and unambiguous, unweighted plane on Dp
    good13 = (As > 10 ** (-30 / 20) * Aw) & (amb < 0.5)
    o = dict(flag_map=fmap.reshape(NE), frac_good=float(good13.sum() / n_all), frac_reliable=float(rel.mean()),
             frac_ambiguous=float(ambc.mean()), frac_weak=float((weak & ~vweak).mean()), frac_very_weak=float(vweak.mean()),
             frac_flagged=float(1 - rel.mean()), n_outliers=int(out.sum()), onset_available=bool(getattr(F, 'has_onset', False)), rel_dB=rel_dB, floor_dB=floor_dB)
    if good13.sum() >= 10:
        y = Dp[good13]; p13 = _plane(u[good13], vv[good13], y, np.ones_like(y)); r13 = y - (p13[0] + p13[1] * u[good13] + p13[2] * vv[good13])
        o['rms_unweighted_plane_ns'] = float(np.sqrt(np.mean(r13 ** 2)))
    if rel.sum() < 10:
        nan = np.nan
        o.update(rms_ns=nan, pp_ns=nan, rms_periods=nan, rms_all_ns=nan, rms_all_periods=nan, steering_error_deg=nan, coherence_length_mm=nan,
                 coherence_length_interp_mm=nan, Gst_dB=nan, dGst_dB=nan, delay_map=np.full(NE, np.nan, np.float32))
        return o
    wr = As[rel]
    p = _plane(u[rel], vv[rel], dly[rel], wr)
    tau = dly - (p[0] + p[1] * u + p[2] * vv); tau = tau - np.average(tau[rel], weights=wr)
    tau = np.where(out, 0.0, tau)
    rv = tau[rel]; rall = tau[~out] - tau[~out].mean()
    Gst = 20 * np.log10(_coh(As, tau, f0) / sAw)
    dm = np.full(n_all, np.nan); dm[vidx] = np.where(out, np.nan, tau)
    gmap = np.zeros(n_all, bool); gmap[vidx[rel]] = True; gmap = gmap.reshape(NE)
    L, Li, _ = coherence(np.where(gmap, dm.reshape(NE), 0.0), gmap)
    ga, ge = p[1] * C0_MM_NS, p[2] * C0_MM_NS
    rms = float(np.sqrt(np.mean(rv ** 2))); rms_all = float(np.sqrt(np.mean(rall ** 2)))
    o.update(rms_ns=rms, rms_periods=rms * f0, pp_ns=float(rv.max() - rv.min()), rms_all_ns=rms_all, rms_all_periods=rms_all * f0,
             rms_raw_ns=float(np.sqrt(np.mean((dly[rel] - dly[rel].mean()) ** 2))),
             steering_error_deg=float(np.degrees(np.arcsin(min(1.0, np.hypot(ga, ge))))),
             steering_error_az_deg=float(np.degrees(np.arcsin(np.clip(ga, -1, 1)))), steering_error_el_deg=float(np.degrees(np.arcsin(np.clip(ge, -1, 1)))),
             plane_ns=dict(offset=float(p[0]), per_mm_az=float(p[1]), per_mm_el=float(p[2])),
             coherence_length_mm=L, coherence_length_interp_mm=Li, Gst_dB=float(Gst), dGst_dB=float(Gc - Gst),
             delay_map=dm.reshape(NE).astype(np.float32))
    return o


def check(st, cons=CONSTRAINTS):
    """list of failed constraints of one per-target score"""
    f = []
    if not (st.get('coverage', 0) >= cons['coverage_min']): f.append('coverage')
    if not (st.get('air_frac', np.inf) <= cons['air_max']): f.append('air')
    if not (st.get('gap_range_mm', np.inf) <= cons['gap_max_mm']): f.append('gap')
    if cons.get('in_view') and not st.get('in_view'): f.append('in_view')
    wf = st.get('window_frac', np.nan)
    if np.isfinite(wf) and not wf >= cons['window_frac_min']: f.append('window')
    return f


def score(pose, fields, projection='ray', detail=True, settings=None, constraints=None):
    """Score one pose against a list of TargetFields. Returns dict(per_target={target: {...}}, min_Gc_dB, min_target, mean_Gc_dB,
    all_in_view, feasible, failed={target: [constraint, ...]}). `settings`: a Settings (default DEFAULT); `constraints`: a dict
    that replaces individual constraint values of the settings."""
    st = (settings or DEFAULT).with_constraints(constraints); constraints = st.constraints
    if not isinstance(fields, (list, tuple)): fields = [fields]
    X = pose.element_positions()
    per = {F.target: score_target(pose, F, X, projection, detail, st) for F in fields}
    g = {t: s['Gc_dB'] for t, s in per.items()}
    fin = {t: x for t, x in g.items() if np.isfinite(x)}
    mt = min(fin, key=fin.get) if len(fin) == len(g) and fin else (next(t for t, x in g.items() if not np.isfinite(x)) if g else None)
    failed = {t: check(s, constraints) for t, s in per.items()}
    return dict(per_target=per, min_Gc_dB=(float(min(g.values())) if len(fin) == len(g) else np.nan), min_target=mt,
                mean_Gc_dB=float(np.mean(list(g.values()))), all_in_view=all(s['in_view'] for s in per.values()),
                feasible=all(not v for v in failed.values()), failed=failed, projection=projection, settings=st.to_dict())


def relative(sc, ref):
    """delta dB (score - reference) per target for Gc, Gu and Gu_plane, and for the min Gc"""
    out = {}
    for t, s in sc['per_target'].items():
        r = ref['per_target'].get(t)
        if r is None: continue
        out[t] = {k: float(s[k] - r[k]) for k in ('Gc_dB', 'Gu_dB', 'Gu_plane_dB') if k in s and k in r}
    return dict(per_target=out, min_Gc_dB=float(sc['min_Gc_dB'] - ref['min_Gc_dB']), min_target=sc.get('min_target'), ref_min_target=ref.get('min_target'))
