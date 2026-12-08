"""Several targets with one transducer pose (placement.score_cap_pose_multi / place_cap_multi).

Synthetic fields only: each target has its own shell of surface patches with one bright lobe."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from skull_transparency import (CapField, CapPose, Registration, score_cap_pose,
                                score_cap_pose_multi, place_cap_multi, place_cap_optimal)
from skull_transparency.transducer import A_HAT_DOMAIN, L_HAT_DOMAIN
from test_cap_placement import _fib_sphere, _keep_all, _synthetic_field, DX, ROC, APER, RAD_MM, TARGET, G_AZ


def _lobe_field(target, az_deg, width_deg=13.0):
    dirs = _fib_sphere(6000)
    g = np.cos(np.deg2rad(az_deg)) * A_HAT_DOMAIN + np.sin(np.deg2rad(az_deg)) * L_HAT_DOMAIN
    ang = np.degrees(np.arccos(np.clip(dirs @ g, -1, 1)))
    Ipk = 0.03 + np.exp(-(ang / width_deg) ** 2)
    rad = np.full(len(dirs), RAD_MM)
    target = np.asarray(target, float)
    reg = Registration(R_mni_to_sim=np.eye(3), dx_mm=DX, target_mni_mm=np.zeros(3),
                       target_fullres_voxel=target)
    return CapField(surf_dir=dirs, E_inv=rad ** 2 * Ipk, normal=dirs.copy(),
                    surf_vox=target + (RAD_MM / DX) * dirs, rad_mm=rad, target_vox=target,
                    dx_mm=DX, tree=cKDTree(dirs), registration=reg)


KW = dict(roc_mm=ROC, aperture_mm=APER, density=0.5)


@pytest.mark.parametrize("objective", ["energy", "amplitude"])
def test_one_target_matches_single_scorer(objective):
    field, _, _ = _synthetic_field()
    pose = CapPose(G_AZ, 0.0, ROC, 0.0, 0.0)
    s = score_cap_pose(field, pose, _keep_all, objective=objective, **KW)
    for combine in ("harmonic", "min", "sum"):
        m = score_cap_pose_multi([field], pose, _keep_all, combine=combine, objective=objective, **KW)
        assert np.isclose(m["J_cap"], s["J_cap"]) and m["n_cap"] == s["n_cap"]
        assert np.isclose(m["J_energy"], s["J_energy"]) and np.isclose(m["J_amplitude"], s["J_amplitude"])
        assert m["window_idx"] == s["window_idx"]


def test_combine_rules_and_power_fraction():
    field, _, _ = _synthetic_field()
    pose = CapPose(G_AZ, 0.0, ROC, 0.0, 0.0)
    J = score_cap_pose(field, pose, _keep_all, **KW)["J_cap"]
    two = [field, field]
    h = score_cap_pose_multi(two, pose, _keep_all, **KW)
    assert np.isclose(h["J_cap"], J / 2) and np.allclose(h["power_fraction"], [0.5, 0.5])
    assert np.isclose(score_cap_pose_multi(two, pose, _keep_all, combine="min", **KW)["J_cap"], J)
    assert np.isclose(score_cap_pose_multi(two, pose, _keep_all, combine="sum", **KW)["J_cap"], 2 * J)
    # a target that needs 3x the intensity takes 3/4 of the power
    w = score_cap_pose_multi(two, pose, _keep_all, target_weights=[1, 3], **KW)
    assert np.allclose(w["power_fraction"], [0.25, 0.75]) and np.isclose(w["J_cap"], J / 4)
    with pytest.raises(ValueError, match="combine"):
        score_cap_pose_multi(two, pose, _keep_all, combine="mean", **KW)
    with pytest.raises(ValueError, match="bone_ray_test"):
        score_cap_pose_multi(two, pose, [_keep_all], **KW)


def test_joint_optimum_serves_both_targets():
    """Two targets 4 mm apart whose best windows are 50 deg apart, more than the cap covers.
    Each single-target optimum starves the other target; the joint optimum serves both."""
    t1 = TARGET
    t2 = TARGET + np.array([0.0, 0.0, 4.0 / DX])
    f1, f2 = _lobe_field(t1, 65.0), _lobe_field(t2, 15.0)
    kw = dict(roc_mm=ROC, aperture_mm=APER, radius_mm=ROC, search_density=0.5, final_density=0.5,
              refine_pose=False, n_az=21, n_el=7, seed_az_deg=40.0, seed_el_deg=0.0,
              az_halfspan_deg=60.0, el_halfspan_deg=20.0)
    own = [place_cap_optimal(f, _keep_all, **kw) for f in (f1, f2)]
    J_own = [score_cap_pose_multi([f1, f2], p.pose, _keep_all, **KW)["J_targets"] for p in own]
    best1, best2 = J_own[0][0], J_own[1][1]                     # each target at its own optimum
    joint = place_cap_multi([f1, f2], _keep_all, **kw)
    Jj = joint.extras["J_targets"]
    worst_single = min(J_own[0][1] / best2, J_own[1][0] / best1)
    worst_joint = min(Jj[0] / best1, Jj[1] / best2)
    assert worst_joint > 2 * worst_single
    assert 15.0 < joint.pose.az_deg < 65.0
    assert joint.extras["combine"] == "harmonic" and len(joint.extras["power_fraction"]) == 2
