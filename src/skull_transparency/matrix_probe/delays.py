"""Per-element transmit delays of a pose, for programming the probe.

By reciprocity, the arrival time at an element of a wave emitted at the target is the time a wave emitted by that element takes
to reach the target. Each element reads the skull-minus-water delay of the lattice ray from the target through its centre, so
a pose that was never simulated gets its delays from the maps of its target without a new solve."""
import json
import numpy as np
from .field import CI
from .pose import _U2, _V2, PITCH
from .scoring import DEFAULT, NE, C0_MM_PER_S, C0_MM_NS, score_target, directivity

DELAYS_FORMAT = 'matrix-probe-delays/1'
FLAGS = {0: 'no map under the element (delay from the fitted plane only; also an element whose map delay is not physical)', 1: 'reliable (band phase delay)',
         2: 'multiple arrivals', 3: 'weak', 4: 'very weak'}


def element_delays(pose, F, settings=None):
    """Transmit delays that focus the probe at `pose` on the target of the TargetField F through the skull.

    Returns a dict of (140, 64) arrays indexed [i, j] (i along the azimuth axis, j along the elevation axis = beam x azimuth;
    element centre = contact + (i - 69.5) pitch azimuth + (j - 31.5) pitch elevation):
      tx_delay_s    full transmit delay, max(Ts) - Ts with Ts = Tw + d: Tw = |element - target| / c0 the arrival time in
                    water and d the skull-minus-water delay of the element. Non-negative; it holds the focusing, the steering
                    and the aberration correction.
      geom_delay_s  focus in water, max(Tw) - Tw (no correction).
      tau_s         residual delay after removing the best-fit plane (the steering term): the aberration alone.
      flag          per element, see FLAGS. Flagged elements (2 - 4) use the onset delay when the field has one
                    (meta['onset_delay_used']), else the band phase delay; either can be off by more than a period there.
                    Elements with no map (0) get the fitted plane only, and so do the elements whose map delay is not
                    physical (more than scoring.OUTLIER_NS from the face median; meta['n_outliers']).
      reliable      flag == 1.
      amplitude_rel skull amplitude of the element relative to the face maximum, with the directivity weight when the
                    settings use it (the amplitude the flags are based on); 0 where there is no map.
    and `meta`: target, frequency, c0, the fraction of the face with a map (coverage; coverage_ok against the settings), the
    plane fitted to the skull-minus-water delay (plane_ns in ns and ns/mm; delay_plane_deg, the refraction tilt it stands
    for, which is not the steering angle of the pose), fractions of all elements per flag, Gc_dB (G_corr of the pose: every
    covered element ideally corrected) and G_plane_only_dB (the gain with the plane alone), the pose in the frame of the maps,
    and the settings. The path between the face and the scalp is taken as water."""
    st = settings or DEFAULT
    X = pose.element_positions(); n = len(X)
    s = score_target(pose, F, X, 'ray', True, st)
    tw = np.linalg.norm(X - F.tq, axis=1) / C0_MM_PER_S                    # s
    tau = np.asarray(s['delay_map'], np.float64).ravel() if s.get('delay_map') is not None else np.full(n, np.nan)
    p = s.get('plane_ns')
    if p is None or not np.isfinite(tau).any():
        raise ValueError(f'no delay map for target {F.target} at this pose (coverage {s.get("coverage", 0):.2f})')
    plane = p['offset'] + p['per_mm_az'] * _U2 + p['per_mm_el'] * _V2      # ns
    flag = np.asarray(s['flag_map'], np.int8).ravel()
    d = np.where(np.isfinite(tau), tau, 0.0) + plane                       # elements without a map follow the plane
    ts = tw + d * 1e-9
    S, w, _ = F.lookup(X, [0, CI['As']]); a = np.where(w > 0.5, S[:, 1] / np.maximum(w, 1e-9), 0.0)
    if st.directivity:
        rt = F.tq - X; a = a * directivity((rt @ pose.beam) / np.linalg.norm(rt, axis=1), F.f0, st.element_width_mm, st.directivity_exponent)
    amax = float(a.max()) if a.max() > 0 else 1.0
    meta = dict(format=DELAYS_FORMAT, target=F.target, f0_Hz=float(F.f0), c0_m_per_s=C0_MM_PER_S * 1e-3, n_azimuth=NE[0], n_elevation=NE[1],
                pitch_mm=PITCH, index_order='array[i, j]: i along the azimuth axis, j along the elevation axis (beam x azimuth)',
                element_centre='contact + (i - 69.5) * pitch * azimuth + (j - 31.5) * pitch * elevation',
                pose=dict(contact=np.asarray(pose.contact, float).tolist(), beam=np.asarray(pose.beam, float).tolist(),
                          azimuth=np.asarray(pose.azimuth, float).tolist(), elevation=np.asarray(pose.elevation, float).tolist()),
                target_position=np.asarray(F.tq, float).tolist(), coverage=float(s['coverage']), coverage_ok=bool(s['coverage'] >= st.coverage_min),
                onset_delay_used=bool(getattr(F, 'has_onset', False)), plane_ns=p,
                delay_plane_deg=dict(azimuth=float(np.degrees(np.arcsin(np.clip(p['per_mm_az'] * C0_MM_NS, -1, 1)))),
                                  elevation=float(np.degrees(np.arcsin(np.clip(p['per_mm_el'] * C0_MM_NS, -1, 1))))),
                fractions={FLAGS[k].split(' (')[0]: float((flag == k).mean()) for k in FLAGS}, n_outliers=int(s.get('n_outliers', 0)),
                Gc_dB=float(s['Gc_dB']), G_plane_only_dB=float(s.get('Gst_dB', np.nan)), rms_tau_ns=float(s.get('rms_ns', np.nan)),
                tx_delay_span_us=float((ts.max() - ts.min()) * 1e6), flags={str(k): v for k, v in FLAGS.items()}, settings=st.to_dict())
    try: meta['pose_acpc'] = pose.to_acpc()
    except FileNotFoundError: pass                                        # no frame transforms loaded
    r = lambda x: x.reshape(NE)
    return dict(tx_delay_s=r(ts.max() - ts), geom_delay_s=r(tw.max() - tw), tau_s=r(np.where(np.isfinite(tau), tau, 0.0) * 1e-9),
                flag=r(flag), reliable=r(flag == 1), amplitude_rel=r((a / amax).astype(np.float32)), meta=meta)


def save_delays(path, delays):
    """write the result of `element_delays` to one .npz (arrays, and `meta` as a JSON string)"""
    np.savez_compressed(path, meta=np.array(json.dumps(delays['meta'], default=float)), **{k: v for k, v in delays.items() if k != 'meta'})
