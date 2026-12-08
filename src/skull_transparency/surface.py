"""External calvarial surface extraction from a speed-of-sound map.

The external surface = bone/tissue boundary voxels whose OUTWARD (away-from-target)
neighbour is tissue and inward neighbour is bone.  We also provide the TRUE local
surface normal (from the smoothed bone-occupancy gradient) -- distinct from the
radial direction (target -> patch), which over-credits obliquely-hit patches."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (binary_erosion, distance_transform_edt, gaussian_filter, label,
                           map_coordinates)


def extract_external_surface(c, target_fullres, bone_threshold=2200.0, probe_vox=2.5):
    """Return (surf_vox (M,3) f8, rhat (M,3) f8) for external-surface voxels.

    ``rhat`` is the RADIAL unit vector (target -> patch); for the true geometric
    normal use :func:`true_normals`.  Matches the legacy extraction in
    ``skull_external_intensity_ppw55.py`` exactly (same erosion / probe / order)."""
    c = np.asarray(c)
    target = np.asarray(target_fullres, float)
    B = c > bone_threshold
    surf = B & ~binary_erosion(B)
    si = np.argwhere(surf).astype(np.float64)
    rhat = si - target
    rhat /= np.linalg.norm(rhat, axis=1, keepdims=True)
    co = map_coordinates(c, (si + probe_vox * rhat).T, order=1)   # speed just OUTWARD
    ci = map_coordinates(c, (si - probe_vox * rhat).T, order=1)   # speed just INWARD
    outer = (co < bone_threshold) & (ci > bone_threshold)
    return si[outer], rhat[outer]


def bone_occupancy(c, bone_threshold=2200.0, c_water=1540.0):
    """Soft bone occupancy: 0 at ``c_water``, 1 from ``2*bone_threshold - c_water`` up, linear
    between, so ``bone_threshold`` sits at 0.5.

    A hard ``c > bone_threshold`` cut puts every boundary on a whole voxel and the normals then
    follow the staircase; the ramp keeps a partial-volume voxel's fraction, and saturating above
    the threshold keeps the diploe's internal speed variation out of the surface gradient."""
    c = np.asarray(c, np.float32)
    if bone_threshold <= c_water:                       # no room for a ramp: fall back to the cut
        return (c > bone_threshold).astype(np.float32)
    return np.clip((c - c_water) / (2.0 * (bone_threshold - c_water)), 0.0, 1.0)


def true_normals(c, pts_fullres, bone_threshold=2200.0, smooth=1.0, h=1.0, c_water=1540.0):
    """Outward unit surface normals at ``pts_fullres`` from the bone-occupancy gradient.

    Central differences of the lightly-smoothed :func:`bone_occupancy`, sampled at the
    (sub-voxel) surface points; outward = direction of *decreasing* occupancy. On the ITRUSST
    skull with partial-volume edges this halves the error against the mesh normals compared
    with the hard-threshold occupancy (median 3.4 -> 1.8 deg)."""
    occ = gaussian_filter(bone_occupancy(c, bone_threshold, c_water), smooth)
    pts = np.asarray(pts_fullres, float)

    def s(off):
        return map_coordinates(occ, (pts + np.asarray(off, float)).T, order=1)

    g = np.stack([s([h, 0, 0]) - s([-h, 0, 0]),
                  s([0, h, 0]) - s([0, -h, 0]),
                  s([0, 0, h]) - s([0, 0, -h])], axis=1)
    nrm = np.linalg.norm(g, axis=1, keepdims=True)
    return -g / np.maximum(nrm, 1e-12)


def smooth_on_surface(surf_vox, values, sigma_vox):
    """Gaussian-smooth per-patch ``values`` along the surface, ``sigma_vox`` in grid voxels.

    The patches are voxel positions, so the smooth is a normalised splat: scatter the values
    and their counts onto the grid, blur both, divide, and read back at the patches. Only the
    surface's own patches contribute, so empty space does not dilute the edge of the map."""
    v = np.asarray(values, float)
    if not sigma_vox:
        return v.copy()
    iv = np.rint(np.asarray(surf_vox, float)).astype(np.int64)
    pad = int(np.ceil(3 * sigma_vox))
    iv = iv - iv.min(0) + pad
    shape = tuple(iv.max(0) + pad + 1)
    num = np.zeros(shape, np.float32)
    den = np.zeros(shape, np.float32)
    np.add.at(num, tuple(iv.T), v)
    np.add.at(den, tuple(iv.T), 1.0)
    num = gaussian_filter(num, sigma_vox, mode="constant")
    den = gaussian_filter(den, sigma_vox, mode="constant")
    return (num[tuple(iv.T)] / np.maximum(den[tuple(iv.T)], 1e-12)).astype(float)


def _face_connected(mask):
    """Voxels of ``mask`` whose connected component (6-connectivity) touches a grid face."""
    lab, _ = label(mask)
    faces = [lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]]
    ids = np.unique(np.concatenate([f.ravel() for f in faces]))
    ids = ids[ids != 0]
    keep = np.zeros(int(lab.max()) + 1, bool)
    keep[ids] = True
    return keep[lab]


def exterior_water(c, inside_vox, bone_threshold=2200.0, return_edt=False):
    """Boolean volume that is True in the water OUTSIDE the skull.

    Water on a real skull is one connected component: the cranial cavity joins the outside
    through the foramen magnum and the other skull-base openings, so a connectivity test
    alone calls the whole cavity "outside" and with it the inner table. Here the openings are
    plugged at their narrowest cross-section by a marker watershed on the distance to bone.
    One marker is the water on the six grid faces and the other is a small ball at
    ``inside_vox``, a point known to be inside the cranial cavity (the target). The two
    floods meet where the passage between them is narrowest.

    If the cavity is already sealed (no water path from ``inside_vox`` to a grid face) the
    result is the face-connected water and no watershed is run. Needs scikit-image otherwise.
    With ``return_edt`` also returns the distance-to-bone map in voxels (float32)."""
    bone = np.asarray(c) > bone_threshold
    water = ~bone
    seed = np.rint(np.asarray(inside_vox, float)).astype(int)
    if np.any(seed < 0) or np.any(seed >= np.asarray(bone.shape)):
        raise ValueError(f"inside_vox {seed.tolist()} is outside the grid {list(bone.shape)}")
    if bone[tuple(seed)]:
        raise ValueError(f"inside_vox {seed.tolist()} is in bone; it must be a water or tissue "
                         "voxel inside the cranial cavity")
    open_water = _face_connected(water)
    edt = distance_transform_edt(water).astype(np.float32) if return_edt else None
    if not open_water[tuple(seed)]:                       # sealed cavity: nothing to plug
        return (open_water, edt) if return_edt else open_water
    try:
        from skimage.segmentation import watershed
    except ImportError as e:                              # pragma: no cover
        raise ImportError("exterior_water needs scikit-image to plug the skull-base openings "
                          "(pip install scikit-image, or the [viz] extra)") from e
    if edt is None:
        edt = distance_transform_edt(water).astype(np.float32)
    markers = np.zeros(bone.shape, np.int32)
    for ax in range(3):
        for side in (0, -1):
            sl = [slice(None)] * 3
            sl[ax] = side
            sl = tuple(sl)
            markers[sl][open_water[sl]] = 1
    r = int(max(1, min(12, np.floor(0.5 * edt[tuple(seed)]))))
    lo = np.maximum(seed - r, 0)
    hi = np.minimum(seed + r + 1, bone.shape)
    g = np.ogrid[tuple(slice(a, b) for a, b in zip(lo, hi))]
    ball = sum((gi - si) ** 2 for gi, si in zip(g, seed)) <= r * r
    sub = markers[tuple(slice(a, b) for a, b in zip(lo, hi))]
    sub[ball & open_water[tuple(slice(a, b) for a, b in zip(lo, hi))]] = 2
    ws = watershed(-edt, markers, mask=open_water)
    ext = ws == 1
    return (ext, edt) if return_edt else ext


def outer_table_mask(c, surf_vox, inside_vox, bone_threshold=2200.0, min_channel_vox=0.0):
    """True for the surface voxels in ``surf_vox`` that lie on the OUTER table of the skull.

    A bone voxel is on the outer table if one of its six neighbours is exterior water (see
    :func:`exterior_water`). Inner-table voxels, and outward-facing bone inside the cranial
    cavity such as the petrous ridge, touch only intracranial water and are rejected. With
    ``min_channel_vox`` > 0 the exterior water must also be reachable from the grid faces
    through channels at least that wide, which rejects the linings of pores, sutures and
    narrow canals that open to the outside.

    A field recorded on an inner-table voxel has not crossed the bone, so by reciprocity it is
    not what a transducer outside the head delivers. Placement objectives must not sum it."""
    ext, edt = exterior_water(c, inside_vox, bone_threshold, return_edt=True)
    if min_channel_vox > 0:
        R = 0.5 * float(min_channel_vox)
        core = _face_connected(ext & (edt > R))
        ext &= distance_transform_edt(~core) <= R + 1.0
    del edt
    sv = np.rint(np.asarray(surf_vox, float)).astype(np.int64)
    shp = ext.shape
    out = np.zeros(len(sv), bool)
    for ax in range(3):
        for s in (-1, 1):
            q = sv.copy()
            q[:, ax] = np.clip(q[:, ax] + s, 0, shp[ax] - 1)
            out |= ext[q[:, 0], q[:, 1], q[:, 2]]
    return out
