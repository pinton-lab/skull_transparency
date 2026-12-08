# Transducer placement for a hologram that covers several targets

This example places a focused transducer with an acoustic hologram (phase-only, uniform
amplitude) so that one pose serves several points in a target volume.

## 1. One outward solve per target point

Pick a few points that span the volume, for example its centre and the extremes along each
principal axis (5 to 7 points). Run the usual chain for each one (`skull-transparency prepare`,
the GPU solve, `skull-transparency extract`), which gives one Field Bundle per point. All
bundles must share the same skull grid.

## 2. Build one CapField per point

```python
import skull_transparency as st

opts = st.TransparencyOptions(outer_table_only=True, smooth_mm=1.0)
fields = [st.CapField.from_transparency_map(
              st.compute_transparency_map(st.load_bundle(b), opts))
          for b in ["bundle_centre", "bundle_anterior", "bundle_posterior", "bundle_lateral"]]
```

`outer_table_only=True` keeps only the patches on the outer table of the skull.

## 3. Joint placement

```python
pl = st.place_cap_multi(
    fields, bone_ray_test,             # one callable, or a list with one per target
    seed_az_deg=80.0, seed_el_deg=0.0,
    ref=0,                             # the geometric focus sits on fields[0] (the centre)
    objective="amplitude",             # phase-only hologram, uniform amplitude
    combine="harmonic",                # common intensity under a shared power budget
    roc_mm=63.2, aperture_mm=64.0,     # set to your transducer
    element_weight=None)               # optional per-element transmission, e.g. 0 in a central hole
print(pl.pose, pl.extras["J_targets"], pl.extras["power_fraction"])
```

`bone_ray_test(cap_pts, target_vox) -> kept_mask` drops the elements whose ray to the target
crosses no bone (the foramen leak). A simple version samples the skull map along each ray:

```python
import numpy as np

b0 = st.load_bundle("bundle_centre")
c = b0.skull_c()
thr = float(b0.physics.get("bone_threshold", 2200.0))

def bone_ray_test(pts, target_vox, n=400, chunk=2000):
    keep = np.zeros(len(pts), bool)
    s = np.linspace(0.0, 1.0, n)[:, None, None]
    hi = np.array(c.shape) - 1
    for i in range(0, len(pts), chunk):
        P = target_vox + s * (pts[i:i + chunk] - target_vox)
        q = np.clip(np.rint(P).astype(int), 0, hi)
        keep[i:i + chunk] = (c[q[..., 0], q[..., 1], q[..., 2]] > thr).any(axis=0)
    return keep
```
 With `combine="harmonic"` the joint value is
`1 / sum_k(w_k / J_k)`, the intensity every target can receive from a shared power budget when
target k needs a relative intensity `w_k` (`target_weights`, default 1). `"min"` maximises the
weakest target and `"sum"` the total.

## What is not modelled yet

- The element directivity cost of steering the hologram away from the geometric focus.
- Coupling between targets closer together than the focal spot (the harmonic rule assumes
  independent foci).
- Positioning error. The hologram is designed for the nominal pose, so a displaced transducer
  shifts the phase correction against the skull.

## Worked example

`pons_250khz/` holds the scripts of a full case study at 250 kHz: 38 outward solves over a pons and
middle cerebellar peduncle target, the joint pose, a balanced multi-focus lens and the full-wave check,
including the effect of moving the bowl by 2 mm or tilting it by 5 deg. See `pons_250khz/README.md`.
