# Matrix-probe pose scoring (`skull_transparency.matrix_probe`)

This module scores the pose of a 140 × 64 element matrix probe (0.208 mm pitch) on the head against one or several brain targets. The scores come from full-wave reciprocity maps that are computed once per target and stored in a data pack. Scoring a pose is then a table lookup that takes tens of milliseconds, so a pose can be optimised or adjusted by hand with the score updating as the probe moves.

The module needs only numpy and scipy. PyTorch is optional and is used only by the batched pose search when a GPU is present.

## Quantities

For each target the maps hold, on the scalp, the amplitude received from a source at the target through the skull (As) and in water (Aw), and the arrival-time difference between the two (the delay). By reciprocity these describe transmission from each probe element to the target.

- **G_corr** is 20 log10(Σ As / Σ Aw) over the elements. It is the focal gain relative to water when every element's delay is corrected.
- **G_uncorr** uses the delays as they are, with the mean removed. **G_uncorr, plane removed** also removes the best-fit plane, which is the gain after steering alone.
- **Coverage** is the fraction of elements that lie on the map. **Air** is the fraction over air. **Gap range** is the spread of the face-to-scalp distance. **Window fraction** is the fraction of elements over the acoustic window of the target.
- **In view** tests whether the target lies within `depth_mm` along the beam and inside the face outline widened by `sector_deg`.
- The **delay map** is the per-element residual delay (140 × 64, ns) after removing the best-fit plane, with its rms, the steering error of the removed plane and the coherence length.

## Settings

All options are fields of `Settings`. A pack can store them in `scoring.json`, and `Settings.from_pack(root)` reads them, so a pack and its settings give the same score wherever they are evaluated.

| field | default | meaning |
|---|---|---|
| `directivity` | `False` | weight As by the element directivity towards the target, cos θ · sinc(k w sin θ / 2) |
| `directivity_exponent` | 1 | power applied to the directivity |
| `element_width_mm` | 0.208 | element width w |
| `sector_deg` | 20 | half-angle of the in-view sector. 0 requires the target under the probe footprint |
| `depth_mm` | 80 | largest target depth along the beam |
| `coverage_min` | 0.97 | constraint |
| `air_max` | 0.02 | constraint |
| `gap_max_mm` | 5 | constraint on the gap range |
| `window_frac_min` | 0.9 | constraint |
| `in_view` | `True` | whether the in-view test is a constraint |
| `rel_dB`, `floor_dB` | −30, −40 | reliability thresholds of the delay map |
| `max_tilt_deg` | 30 | largest tilt from the scalp normal in the pose search |

The directivity model is geometric and ignores refraction in the skull.

## Data pack

```
<pack>/
  frames.json            q_to_acpc, acpc_to_q (4 x 4, mm)
  scoring.json           optional, the Settings
  poses.json             optional, stored poses (side, band, poses[])
  fields/<design>_<side>_<target>_f<band>.npz
```

The maps are stored in the simulation frame q. `frames.json` gives the transform to the subject's anatomical frame (ACPC, RAS, mm, origin at the anterior commissure). The arrays of a field file are listed in the docstring of `matrix_probe/field.py`. A folder that holds several packs can be passed wherever a pack root is expected.

A pack contains geometry derived from one person's images. Treat it as participant data.

## Use

```python
import skull_transparency.matrix_probe as mp

pack = "/path/to/pack"
st = mp.Settings.from_pack(pack)
F = [mp.load_target("f1p5", "left", t, band=1.5, data=pack) for t in ("A", "B")]

# a pose given in the anatomical frame
pose = mp.Pose.from_acpc(contact, beam, array_axis)
sc = mp.score(pose, F, settings=st)
sc["per_target"]["A"]["Gc_dB"], sc["feasible"], sc["failed"]

# slide 2 mm along the array axis and rotate by 10 degrees, staying seated on the scalp
pose2 = mp.move(pose, du_mm=2.0, drot_deg=10.0, field=F[0])

# joint optimum over the targets
best, best_score = mp.reference("left", ["A", "B"], band=1.5, data=pack, method="batch", settings=st)
best.to_acpc()
```

A pose is a contact point (the centre of the probe face), a unit beam direction into the head and a unit vector along the 140-element axis. Element (i, j) is at contact + (i − 69.5)·0.208·azimuth + (j − 31.5)·0.208·elevation, with elevation = beam × azimuth.

## Transmit delays for a pose

`element_delays(pose, field, settings)` returns the per-element delays that focus the probe on the field's target through the skull, as 140 × 64 arrays in seconds.

- `tx_delay_s` is the full transmit delay, max(Ts) − Ts, where Ts is the arrival time at the element of a wave from the target through the skull. It holds the focusing, the steering and the aberration correction, and can be programmed directly.
- `geom_delay_s` is the focus in water, with no correction.
- `tau_s` is the aberration alone, after removing the best-fit plane.
- `flag` marks each element as reliable (1), less reliable because of multiple arrivals or a weak signal (2 to 4), or without a map (0). Elements flagged 2 to 4 can be off by more than a period. Elements without a map get the fitted plane only, and `meta['coverage']` gives the fraction of the face that has a map.

Each element reads the delay of the lattice ray from the target through its centre, so a pose that was never simulated gets its delays from the maps of its target. The delays hold for that target and frequency, and for a probe inside the simulated scalp patch. The path between the probe face and the scalp is taken as water. `save_delays(path, delays)` writes the result to one `.npz`.

Element (i, j) has its centre at contact + (i − 69.5) · 0.208 mm · azimuth + (j − 31.5) · 0.208 mm · elevation, with elevation = beam × azimuth.
