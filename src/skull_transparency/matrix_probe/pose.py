"""Probe pose, seating on the scalp, sliding.

Conventions (q frame, mm): beam = unit vector into the head; azimuth = unit vector along the 140-element axis; elevation =
beam x azimuth (64-element axis). Face centre at `contact`. Untilted seat: beam = -n (n = outward scalp normal, 10 mm plane
fit), azimuth = cos(rot) e_s + sin(rot) e_a with e_s = z projected on the tangent plane and
e_a = e_s x n (rotation 0 = 140-element axis towards superior).
Tilts pivot about the face centre: tilt_lat tips the beam towards +azimuth (rotation about the elevation axis), then
tilt_elev tips it towards +elevation (rotation about the new azimuth axis).
"""
from dataclasses import dataclass, field as dfield
from typing import Optional
import numpy as np
from . import frames

ZHAT = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


@dataclass
class Pose:
    contact: np.ndarray                     # face centre, q frame mm
    beam: np.ndarray                        # unit, into the head
    azimuth: np.ndarray                     # unit, along the 140-element axis (orthogonalised to beam)
    surface: str = 'scalp'                  # how it was seated ('scalp' | 'skull' | 'given')
    skull_point: Optional[np.ndarray] = None
    normal: Optional[np.ndarray] = None     # outward scalp normal at the contact used for seating
    rot_deg: Optional[float] = None
    tilt_elev_deg: Optional[float] = None
    tilt_lat_deg: Optional[float] = None
    meta: dict = dfield(default_factory=dict)

    def __post_init__(self):
        self.contact = np.asarray(self.contact, float); self.beam = _unit(self.beam)
        a = np.asarray(self.azimuth, float); a = a - (a @ self.beam) * self.beam; self.azimuth = _unit(a)

    @property
    def elevation(self):
        return np.cross(self.beam, self.azimuth)

    def element_positions(self):
        """(140*64, 3) element centres, row-major (azimuth index i, elevation index j)"""
        return self.contact + _U2[:, None] * self.azimuth + _V2[:, None] * self.elevation

    def to_acpc(self):
        return dict(contact=frames.q2acpc(self.contact).tolist(), beam=frames.dq2acpc(self.beam).tolist(), azimuth=frames.dq2acpc(self.azimuth).tolist())

    @classmethod
    def from_acpc(cls, contact, beam, azimuth, **kw):
        b = frames.dacpc2q(beam); a = frames.dacpc2q(azimuth)
        return cls(frames.acpc2q(contact), b, a, surface='given', **kw)

    def to_dict(self):
        d = dict(contact_q=self.contact.tolist(), beam_q=self.beam.tolist(), azimuth_q=self.azimuth.tolist(), surface=self.surface,
                 rot_deg=self.rot_deg, tilt_elev_deg=self.tilt_elev_deg, tilt_lat_deg=self.tilt_lat_deg)
        if self.skull_point is not None: d['skull_point_q'] = np.asarray(self.skull_point).tolist()
        return d


PITCH = 0.208
_U = (np.arange(140) - 69.5) * PITCH
_V = (np.arange(64) - 31.5) * PITCH
_U2 = np.repeat(_U, 64)
_V2 = np.tile(_V, 140)


def tangent_frame(n):
    """(e_s, e_a): tangent axes at outward normal n, e_s = z projected on the tangent plane, e_a = e_s x n"""
    es = ZHAT - (ZHAT @ n) * n; es /= np.linalg.norm(es); return es, np.cross(es, n)


def orient(n, rot_deg, tilt_elev_deg=0.0, tilt_lat_deg=0.0):
    """(beam, azimuth) from the outward normal, rotation and the two tilts"""
    es, ea = tangent_frame(n); p = np.radians(rot_deg)
    a0 = np.cos(p) * es + np.sin(p) * ea; b0 = -n; el0 = np.cross(b0, a0)
    tl = np.radians(tilt_lat_deg); b1 = np.cos(tl) * b0 + np.sin(tl) * a0; a1 = -np.sin(tl) * b0 + np.cos(tl) * a0
    te = np.radians(tilt_elev_deg); b2 = np.cos(te) * b1 + np.sin(te) * el0
    return _unit(b2), _unit(a1)


def decompose(n, beam, azimuth):
    """inverse of orient: (rot_deg, tilt_elev_deg, tilt_lat_deg)"""
    es, ea = tangent_frame(n); a = _unit(azimuth)
    sl = float(np.clip(a @ n, -1, 1)); tl = np.arcsin(sl)
    a0 = a - sl * n; a0 /= np.linalg.norm(a0); rot = np.degrees(np.arctan2(a0 @ ea, a0 @ es))
    el0 = np.cross(-n, a0); b1 = np.cos(tl) * (-n) + np.sin(tl) * a0
    te = np.arctan2(beam @ el0, beam @ b1)
    return float(rot), float(np.degrees(te)), float(np.degrees(tl))


def scalp_from_skull(skull_pt, field, n_skull=None, iters=12):
    """scalp point reached from a point on the outer-skull standoff surface along the skull's outward normal"""
    s = field.project(skull_pt, 'skull')[0]
    n = field.normal_at(s, 'skull') if n_skull is None else n_skull
    if n is None: raise ValueError('no skull surface around this point')
    def f(t):
        X = s + t * n; rs, r = field.radius(X, 'skin'); return float(r[0] - rs[0])
    t0, t1 = 0.0, 8.0; f0, f1 = f(t0), f(t1)
    if not np.isfinite(f0) or not np.isfinite(f1): raise ValueError('scalp not found along the skull normal (off the map)')
    for _ in range(iters):                                       # secant on the radial distance outside the scalp
        if abs(f1 - f0) < 1e-12: break
        t2 = t1 - f1 * (t1 - t0) / (f1 - f0); t0, f0 = t1, f1; t1 = float(np.clip(t2, -5, 40)); f1 = f(t1)
        if not np.isfinite(f1): raise ValueError('scalp not found along the skull normal')
        if abs(f1) < 1e-4: break
    return field.project(s + t1 * n, 'skin')[0], s, n


def seat(surface, point_q, rot_deg=0.0, tilt_elev_deg=0.0, tilt_lat_deg=0.0, field=None, lift=False):
    """Seat the probe face centre on the scalp along the local normal.
    surface='scalp': point_q is projected radially (from field's target) onto the scalp surface.
    surface='skull': point_q is projected onto the outer-skull standoff surface and the contact is the scalp point along the skull's
    outward normal from it (so an optimum can be parametrised by skull points while the face sits on the scalp).
    The scalp surface is the skin recorder surface of the maps (2 voxels outside the CT skin).
    lift=True moves the face out along -beam until no element lies inside the scalp (radial test); default False."""
    if field is None: raise ValueError('seat needs a TargetField')
    point_q = np.asarray(point_q, float)
    if surface in ('scalp', 'skin'):
        c = field.project(point_q, 'skin')[0]; sp = None
    elif surface == 'skull':
        c, sp, _ = scalp_from_skull(point_q, field)
    else:
        raise ValueError(surface)
    if not np.isfinite(c).all(): raise ValueError('point is off the map of ' + field.target)
    n = field.normal_at(c, 'skin')
    if n is None: raise ValueError('no scalp surface around this point')
    beam, a = orient(n, rot_deg, tilt_elev_deg, tilt_lat_deg)
    p = Pose(c, beam, a, surface='scalp' if sp is None else 'skull', skull_point=sp, normal=n, rot_deg=float(rot_deg),
             tilt_elev_deg=float(tilt_elev_deg), tilt_lat_deg=float(tilt_lat_deg))
    if lift:
        X = p.element_positions(); rs, r = field.radius(X, 'skin'); g = r - rs
        if np.isfinite(g).any() and np.nanmin(g) < 0:
            # radial gap -> distance along the beam, approximately: divide by the cosine between ray and -beam
            d = (X - field.tq) / r[:, None]; cs = np.clip(-(d @ p.beam), 0.2, 1); up = float(np.nanmax(-g / cs))
            p.contact = p.contact - up * p.beam; p.meta['lift_mm'] = up
    return p


def seat_params(pose, field):
    """(normal, rot, tilt_elev, tilt_lat) of a pose; derived from the local scalp normal when the pose was not seated here"""
    if pose.rot_deg is not None and pose.normal is not None:
        return pose.normal, pose.rot_deg, pose.tilt_elev_deg, pose.tilt_lat_deg
    n = field.normal_at(field.project(pose.contact, 'skin')[0], 'skin')
    return (n,) + decompose(n, pose.beam, pose.azimuth)


def move(pose, du_mm=0.0, dv_mm=0.0, drot_deg=0.0, dtilt_elev_deg=0.0, dtilt_lat_deg=0.0, field=None, lift=False):
    """Slide the contact by du along the (untilted) azimuth axis and dv along the elevation axis in the tangent plane, re-seat on
    the scalp at the new point with the local normal, and add the rotation / tilt increments."""
    n, rot, te, tl = seat_params(pose, field)
    es, ea = tangent_frame(n); p = np.radians(rot); a0 = np.cos(p) * es + np.sin(p) * ea; el0 = np.cross(-n, a0)
    target = pose.contact + du_mm * a0 + dv_mm * el0
    return seat('scalp', target, rot + drot_deg, te + dtilt_elev_deg, tl + dtilt_lat_deg, field, lift=lift)
