"""matrix_probe: pose scoring on a synthetic data pack (a spherical scalp centred on the target, uniform transmission)."""
import json

import numpy as np
import pytest

import skull_transparency.matrix_probe as mp
from skull_transparency.matrix_probe import batch, field, frames, scoring

R_SKIN, R_SKULL, T_AMP = 70.0, 62.0, 0.5       # mm, mm, skull / water amplitude ratio


def _rigid():
    """a rigid q -> ACPC transform (rotation about z by 20 deg, then a shift)"""
    a = np.radians(20.0); M = np.eye(4)
    M[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]; M[:3, 3] = [3.0, -5.0, 7.0]
    return M


@pytest.fixture(scope='module')
def pack(tmp_path_factory):
    """pack with one right-side target at the origin: every ray valid, As = T_AMP * Aw, no delay, scalp sphere of radius R_SKIN"""
    root = tmp_path_factory.mktemp('pack'); (root / 'fields').mkdir()
    d = 0.002; al = np.arange(-0.6, 0.6, d); be = np.arange(-0.6, 0.6, d); sh = (len(al), len(be))
    one = np.ones(sh, bool); zero = np.zeros(sh, np.float16)
    meta = dict(format=field.FORMAT, design='syn', side='right', target='T', band=1.5, amp_scale=1.0, rskin_offset_mm=R_SKIN,
                rskull_offset_mm=R_SKULL, has_window=True, has_onset=False, best_Gc=None, own_best_window={})
    np.savez(root / 'fields' / field.field_name('syn', 'right', 'T', 1.5), meta=np.array(json.dumps(meta)), alpha=al, beta=be,
             target_q=np.zeros(3), V=one, Vsk=one, As=np.full(sh, T_AMP, np.float16), Aw=np.ones(sh, np.float16),
             Dp=np.zeros(sh, np.float32), amb=~one, air=~one, win=one, rskin=zero, rskull=zero, thick=zero, inc=zero,
             dDon=zero, win_centres=np.array([[R_SKIN, 0, 0]], np.float32))
    M = _rigid()
    (root / 'frames.json').write_text(json.dumps(dict(q_to_acpc=M.tolist(), acpc_to_q=np.linalg.inv(M).tolist())))
    return root


@pytest.fixture(scope='module')
def F(pack):
    return mp.load_target('syn', 'right', 'T', 1.5, data=str(pack))


def test_load_and_surfaces(F, pack):
    assert mp.available(str(pack)) == [('syn', 'right', 'T', 1.5)]
    X = np.array([[100.0, 10.0, -5.0]])
    assert np.allclose(np.linalg.norm(F.project(X, 'skin'), axis=1), R_SKIN, atol=1e-3)
    assert np.allclose(np.linalg.norm(F.project(X, 'skull'), axis=1), R_SKULL, atol=1e-3)
    n = F.normal_at(np.array([R_SKIN, 0, 0]), 'skin')
    assert np.allclose(n, [1, 0, 0], atol=1e-3)


def test_unknown_field_format_is_refused(pack, tmp_path):
    src = pack / 'fields' / field.field_name('syn', 'right', 'T', 1.5)
    with np.load(src) as z: d = {k: z[k] for k in z.files}
    meta = json.loads(str(d['meta'])); meta['format'] = 'something-else/9'; d['meta'] = np.array(json.dumps(meta))
    (tmp_path / 'fields').mkdir(); np.savez(tmp_path / 'fields' / src.name, **d)
    with pytest.raises(ValueError, match='field format'):
        mp.load_target('syn', 'right', 'T', 1.5, data=str(tmp_path))


def test_orient_decompose_roundtrip():
    n = np.array([0.8, 0.5, 0.33]); n /= np.linalg.norm(n)
    for rot, te, tl in [(0, 0, 0), (35, 0, 0), (-70, 12, -8), (120, -15, 20)]:
        beam, az = mp.orient(n, rot, te, tl)
        assert abs(beam @ az) < 1e-12
        r, e, l = mp.decompose(n, beam, az)
        assert np.allclose([e, l], [te, tl], atol=1e-9)
        assert abs((r - rot + 90) % 180 - 90) < 1e-9 or abs(r - rot) < 1e-9


def test_uniform_transmission_score(F):
    p = mp.seat('scalp', [R_SKIN, 0, 0], 30.0, field=F)
    assert np.allclose(p.beam, [-1, 0, 0], atol=1e-3) and np.allclose(p.contact, [R_SKIN, 0, 0], atol=1e-3)
    sc = mp.score(p, F); s = sc['per_target']['T']
    g = 20 * np.log10(T_AMP)
    assert abs(s['Gc_dB'] - g) < 0.01 and abs(s['Gu_dB'] - g) < 0.01      # no delay: uncorrected = corrected
    assert s['coverage'] == 1.0 and s['air_frac'] == 0.0 and s['window_frac'] == 1.0
    assert abs(s['depth_mm'] - R_SKIN) < 1e-3 and s['steer_deg'] < 0.01 and s['in_view'] and s['in_prism']
    # flat face on a sphere: the gap range is the sagitta of the face half-diagonal
    hd = np.hypot(field.PL, field.PW) / 2; sag = np.sqrt(R_SKIN ** 2 + hd ** 2) - R_SKIN
    assert abs(s['gap_range_mm'] - sag) < 0.05
    assert sc['feasible'] and sc['min_target'] == 'T' and s['delay_map'].shape == (140, 64)
    assert s['rms_ns'] < 1e-3


def test_move_stays_on_scalp(F):
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, field=F)
    q = mp.move(p, du_mm=4.0, dv_mm=-3.0, drot_deg=20.0, dtilt_lat_deg=5.0, field=F)
    assert abs(np.linalg.norm(q.contact) - R_SKIN) < 1e-2
    assert abs(np.linalg.norm(q.contact - p.contact) - 5.0) < 0.05
    assert abs(q.rot_deg - 20.0) < 1e-9 and abs(q.tilt_lat_deg - 5.0) < 1e-9


def test_directivity_model_and_ordering(F):
    th = np.radians(30.0); x = np.pi * 0.208 * 1.5e6 / scoring.C0_MM_PER_S * np.sin(th)
    assert scoring.directivity(1.0, 1.5e6) == 1.0
    assert abs(scoring.directivity(np.cos(th), 1.5e6) - np.cos(th) * np.sin(x) / x) < 1e-12
    assert abs(scoring.directivity(np.cos(th), 1.5e6, exponent=2.0) - (np.cos(th) * np.sin(x) / x) ** 2) < 1e-12
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, tilt_lat_deg=12.0, field=F)
    g0 = mp.score(p, F, detail=False)['min_Gc_dB']
    g1 = mp.score(p, F, detail=False, settings=mp.Settings(directivity=True))['min_Gc_dB']
    g2 = mp.score(p, F, detail=False, settings=mp.Settings(directivity=True, directivity_exponent=2.0))['min_Gc_dB']
    assert g2 < g1 < g0
    assert 1.8 < (g0 - g2) / (g0 - g1) < 2.2                                # squaring about doubles the loss in dB


def test_footprint_constraint(F):
    # tilted by 20 deg the target is 24 mm off the beam axis at the face: inside the 20 deg sector, outside the footprint
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, tilt_lat_deg=20.0, field=F)
    a = mp.score(p, F, detail=False)
    b = mp.score(p, F, detail=False, settings=mp.Settings(sector_deg=0.0))
    assert a['per_target']['T']['in_view'] and not a['per_target']['T']['in_prism']
    assert not b['per_target']['T']['in_view'] and 'in_view' in b['failed']['T'] and not b['feasible']
    assert 'in_view' not in a['failed']['T']


def test_constraints_override(F):
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, field=F)
    sc = mp.score(p, F, detail=False, constraints=dict(gap_max_mm=0.5))
    assert sc['failed']['T'] == ['gap'] and sc['settings']['gap_max_mm'] == 0.5


@pytest.mark.parametrize('st', [mp.Settings(), mp.Settings(directivity=True, directivity_exponent=2.0, sector_deg=0.0)])
def test_batch_matches_scalar(F, st):
    rng = np.random.default_rng(0)
    poses = [mp.seat('scalp', [R_SKIN, *rng.uniform(-8, 8, 2)], rng.uniform(0, 180), *rng.uniform(-20, 20, 2), field=F) for _ in range(6)]
    be = batch.Backend('numpy'); tab = batch._Tab(F, be)
    r = batch.score_batch(be, [tab], np.array([p.contact for p in poses]), np.array([p.beam for p in poses]),
                          np.array([p.azimuth for p in poses]), settings=st)[0]
    for i, p in enumerate(poses):
        s = mp.score(p, F, detail=False, settings=st)['per_target']['T']
        assert abs(r['Gc'][i] - s['Gc_dB']) < 2e-3 and abs(r['cov'][i] - s['coverage']) < 1e-6
        assert abs(r['gap_range'][i] - s['gap_range_mm']) < 2e-3 and bool(r['in_view'][i]) == s['in_view']


def test_reference_finds_the_axis(F, pack):
    """with uniform transmission and directivity, the best pose points the beam at the target"""
    st = mp.Settings(directivity=True, directivity_exponent=2.0, sector_deg=0.0)
    p, sc = mp.own_best(F, method='batch', backend='numpy', settings=st)
    assert sc['feasible'] and sc['per_target']['T']['steer_deg'] < 3.0
    assert sc['reference']['constraints'] == st.constraints


def test_settings_roundtrip(tmp_path):
    st = mp.Settings(directivity=True, directivity_exponent=2.0, sector_deg=0.0, gap_max_mm=4.0)
    st.save(tmp_path / 'scoring.json')
    assert mp.Settings.from_pack(str(tmp_path)) == st
    assert mp.Settings.from_pack(str(tmp_path / 'nowhere')) == mp.Settings()
    with pytest.raises(ValueError, match='unknown scoring settings'):
        mp.Settings.from_dict(dict(not_a_setting=1))
    with pytest.raises(ValueError, match='format'):
        mp.Settings.from_dict(dict(format='other/1'))


def test_frames_roundtrip(F):
    M = _rigid(); p = mp.seat('scalp', [R_SKIN, 3.0, -2.0], 40.0, 5.0, -7.0, field=F)
    a = p.to_acpc()
    assert np.allclose(a['contact'], M[:3, :3] @ p.contact + M[:3, 3]) and np.allclose(a['beam'], M[:3, :3] @ p.beam)
    q = mp.Pose.from_acpc(a['contact'], a['beam'], a['azimuth'])
    assert np.allclose(q.contact, p.contact) and np.allclose(q.beam, p.beam) and np.allclose(q.azimuth, p.azimuth)
    assert np.allclose(frames.acpc2q(frames.q2acpc([1.0, 2.0, 3.0])), [1.0, 2.0, 3.0])


def test_coherence_length_of_a_known_field():
    """white noise smoothed by a Gaussian of sigma s has correlation exp(-d^2 / 4 s^2): 1/e at d = 2 s (2.83 mm here)"""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(0)
    x = gaussian_filter(rng.standard_normal((140 * 4, 64 * 4)), 2.0 / 0.208 / np.sqrt(2), mode='wrap')[:140, :64]
    L, Li, C1 = mp.coherence(x, np.ones((140, 64), bool))
    assert abs(Li - 2.83) < 0.4


def test_element_delays_without_aberration(F, tmp_path):
    """no skull delay: the transmit delay is the water focus, max|x - t| / c0 - |x - t| / c0"""
    p = mp.seat('scalp', [R_SKIN, 2.0, -3.0], 25.0, tilt_lat_deg=8.0, field=F)
    d = mp.element_delays(p, F)
    r = np.linalg.norm(p.element_positions(), axis=1).reshape(140, 64) / scoring.C0_MM_PER_S
    assert d['tx_delay_s'].shape == (140, 64) and d['tx_delay_s'].min() == 0.0
    assert np.allclose(d['geom_delay_s'], r.max() - r, atol=1e-12)
    assert np.allclose(d['tx_delay_s'], d['geom_delay_s'], atol=1e-10) and np.abs(d['tau_s']).max() < 1e-10
    assert d['reliable'].all() and np.allclose(d['amplitude_rel'], 1.0, atol=1e-3)
    assert d['meta']['format'] == 'matrix-probe-delays/1' and abs(d['meta']['Gc_dB'] - 20 * np.log10(T_AMP)) < 0.01
    mp.save_delays(tmp_path / 'd.npz', d)
    with np.load(tmp_path / 'd.npz') as z:
        assert np.array_equal(z['tx_delay_s'], d['tx_delay_s']) and json.loads(str(z['meta']))['target'] == 'T'


def test_element_delays_follow_the_map(pack, tmp_path):
    """a skull delay that varies over the scalp is read on the ray target -> element and added to the water arrival time"""
    src = pack / 'fields' / field.field_name('syn', 'right', 'T', 1.5)
    with np.load(src) as z: d = {k: z[k] for k in z.files}
    al, be = d['alpha'], d['beta']; K = 900.0                              # ns per rad in alpha, and a quadratic term in beta
    d['Dp'] = (K * al[:, None] + 4000.0 * be[None, :] ** 2).astype(np.float32)
    (tmp_path / 'fields').mkdir(); np.savez(tmp_path / 'fields' / src.name, **d)
    (tmp_path / 'frames.json').write_text((pack / 'frames.json').read_text())
    F2 = mp.load_target('syn', 'right', 'T', 1.5, data=str(tmp_path))
    p = mp.seat('scalp', [R_SKIN, -4.0, 5.0], 60.0, tilt_elev_deg=6.0, field=F2)
    out = mp.element_delays(p, F2); X = p.element_positions()
    a = np.arctan2(X[:, 1], X[:, 0]); b = np.arcsin(X[:, 2] / np.linalg.norm(X, axis=1))
    want = (K * a + 4000.0 * b ** 2).reshape(140, 64)                      # ns
    got = (out['geom_delay_s'] - out['tx_delay_s']) * 1e9                  # skull-minus-water delay up to a constant
    assert np.std(got - want) < 0.5
    assert np.abs(out['tau_s']).max() * 1e9 > 1.0                          # the quadratic term is not a plane


def test_unknown_constraint_is_refused(F):
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, field=F)
    with pytest.raises(ValueError, match='unknown constraints'):
        mp.score(p, F, detail=False, constraints=dict(gap_max=0.5))


def test_beam_pointing_away_scores_nan(F):
    """with directivity no element radiates towards a target behind the face: no gain, no crash"""
    p = mp.seat('scalp', [R_SKIN, 0, 0], 0.0, field=F)
    q = mp.Pose(p.contact, -p.beam, p.azimuth)
    s = mp.score(q, F, detail=False, settings=mp.Settings(directivity=True))
    assert np.isnan(s['min_Gc_dB']) and not s['feasible']


def test_a_delay_that_is_not_physical_does_not_reach_the_transmit_delays(pack, tmp_path):
    """a few rays whose phase was not unwrapped (hundreds of microseconds) must not set the delay range of the face"""
    src = pack / 'fields' / field.field_name('syn', 'right', 'T', 1.5)
    with np.load(src) as z: d = {k: z[k] for k in z.files}
    Dp = np.zeros(d['Dp'].shape, np.float32); i, j = Dp.shape[0] // 2, Dp.shape[1] // 2; Dp[i:i + 3, j:j + 3] = 3.0e5
    d['Dp'] = Dp
    (tmp_path / 'fields').mkdir(); np.savez(tmp_path / 'fields' / src.name, **d)
    (tmp_path / 'frames.json').write_text((pack / 'frames.json').read_text())
    F3 = mp.load_target('syn', 'right', 'T', 1.5, data=str(tmp_path))
    p = mp.seat('scalp', [R_SKIN, 0.0, 0.0], 0.0, field=F3)
    out = mp.element_delays(p, F3)
    n = out['meta']['n_outliers']
    assert 0 < n < 20 and (out['flag'] == 0).sum() == n
    assert out['tx_delay_s'].max() < 10e-6 and np.abs(out['tau_s']).max() * 1e9 < scoring.OUTLIER_NS
    assert out['meta']['rms_tau_ns'] < 1000.0
