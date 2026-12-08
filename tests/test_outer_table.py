"""Outer-table classification (manuscript bug ledger item 3).

On a real skull the cranial cavity joins the outside through the skull-base openings, so
"bone next to face-connected water" is the inner table as well as the outer one. These tests
build a bone shell with a hole and check that the inner table is rejected."""
import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

import skull_transparency as st
from skull_transparency.surface import _face_connected, exterior_water, outer_table_mask

N = 64
CEN = np.array([32, 32, 32])
R_IN, R_OUT = 18.0, 24.5


def _shell(hole=True):
    g = np.indices((N, N, N)).astype(float)
    r = np.sqrt(sum((g[i] - CEN[i]) ** 2 for i in range(3)))
    bone = (r >= R_IN) & (r <= R_OUT)
    if hole:                                              # a "foramen" through the shell along -z
        rho = np.hypot(g[0] - CEN[0], g[1] - CEN[1])
        bone &= ~((rho <= 5.0) & (g[2] < CEN[2]))
    c = np.where(bone, 2900.0, 1500.0).astype(np.float32)
    return c, bone, r


def _boundary(bone):
    return np.argwhere(bone & ~binary_erosion(bone))


def test_connectivity_alone_calls_the_inner_table_outside():
    """The defect: with a hole in the shell all water is one face-connected component."""
    c, bone, r = _shell(hole=True)
    naive = bone & binary_dilation(_face_connected(~bone))
    assert naive[CEN[0], CEN[1], CEN[2] + 18]            # inner-table voxel opposite the hole


def test_exterior_water_plugs_the_opening():
    pytest.importorskip("skimage")
    c, bone, r = _shell(hole=True)
    ext = exterior_water(c, CEN)
    assert not ext[tuple(CEN)]
    assert ext[2, 2, 2] and ext[CEN[0], CEN[1], CEN[2] + 30]
    water = ~bone
    assert not ext[water & (r < R_IN - 1)].any()         # the cavity is intracranial
    far = water & (r > R_OUT + 6)                        # well clear of the plug
    assert ext[far].all()


def test_outer_table_mask_rejects_the_inner_table():
    pytest.importorskip("skimage")
    c, bone, r = _shell(hole=True)
    sv = _boundary(bone)
    rs = np.linalg.norm(sv - CEN, axis=1)
    rho = np.hypot(sv[:, 0] - CEN[0], sv[:, 1] - CEN[1])
    away = (rho > 9) | (sv[:, 2] > CEN[2])               # not on the lining of the hole
    m = outer_table_mask(c, sv, CEN)
    assert m[away & (rs > R_OUT - 1.5)].all()
    assert not m[away & (rs < R_IN + 1.5)].any()


def test_sealed_cavity_needs_no_watershed_and_seed_is_validated():
    c, bone, r = _shell(hole=False)
    ext = exterior_water(c, CEN)
    assert not ext[tuple(CEN)] and ext[1, 1, 1]
    sv = _boundary(bone)
    rs = np.linalg.norm(sv - CEN, axis=1)
    m = outer_table_mask(c, sv, CEN)
    assert m[rs > R_OUT - 1.5].all() and not m[rs < R_IN + 1.5].any()
    with pytest.raises(ValueError, match="in bone"):
        exterior_water(c, CEN + [0, 0, 20])
    with pytest.raises(ValueError, match="outside the grid"):
        exterior_water(c, [N + 5, 0, 0])


def test_min_channel_drops_pore_linings():
    c, bone, r = _shell(hole=False)
    c = c.copy()
    x0 = CEN[0] + 24                                      # outermost bone voxel on the +x axis
    assert c[x0, CEN[1], CEN[2]] > 2200 and c[x0 + 1, CEN[1], CEN[2]] < 2200
    c[x0 - 2:x0 + 1, CEN[1], CEN[2]] = 1500.0             # a blind pore, 1 voxel wide, 3 deep
    bottom = np.array([[x0 - 3, CEN[1], CEN[2]]])         # bone under the pore
    flat = np.array([[CEN[0], CEN[1] + 24, CEN[2]]])      # ordinary outer-table voxel
    assert outer_table_mask(c, bottom, CEN)[0]
    assert not outer_table_mask(c, bottom, CEN, min_channel_vox=4.0)[0]
    assert outer_table_mask(c, flat, CEN, min_channel_vox=4.0)[0]


def test_transparency_option_keeps_a_subset(synthetic_bundle):
    b = st.load_bundle(synthetic_bundle)
    full = st.compute_transparency_map(b)
    out = st.compute_transparency_map(b, st.TransparencyOptions(outer_table_only=True))
    assert 0 < len(out.surf_vox) <= len(full.surf_vox)
    assert out.meta["outer_table_only"] and out.meta["n_patches_before_outer_table"] == len(full.surf_vox)
    key = {tuple(v): p for v, p in zip(full.surf_vox.astype(int), full.Pmax)}
    assert all(np.isclose(key[tuple(v)], p) for v, p in zip(out.surf_vox.astype(int), out.Pmax))
    sub = full.subset(np.arange(len(full.surf_vox)) % 2 == 0)
    assert len(sub.surf_vox) == (len(full.surf_vox) + 1) // 2 and sub.registration is full.registration


def test_package_exports():
    missing = [n for n in st.__all__ if not hasattr(st, n)]
    assert not missing, f"named in __all__ but not importable: {missing}"
    assert st.outer_table_mask is outer_table_mask and st.exterior_water is exterior_water
