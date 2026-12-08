# Pons and peduncle case study at 250 kHz (hologram, many targets)

These are the scripts behind the 250 kHz case study in the collaborator report of December 2026. They
place a focused bowl with a phase-only lens over a pons and middle cerebellar peduncle target (22.5 mL,
38 lens design points), design the lens, and check the focus through the skull with the full-wave
solver. They run on the lab's Halle skull CT and MNI frame, whose paths are lab-internal, so treat
them as a template for your own CT, target and transducer.

| Step | Script | What it does |
|---|---|---|
| 0 | `s0_medium_targets.py` | 1 mm medium (4x4x4 block mean of the 0.25 mm speed map, 6.2 points per wavelength at 250 kHz, 30 mm water pad) and the outer-table surface recorders |
| 0b | `t0_shape.py` | target shape (Harvard-Oxford brainstem at pontine levels plus two 5 mm tubes along the middle cerebellar peduncles) and the lens design points (farthest-point sampling at 9 mm, pons centre first) |
| 1 | `s1_outward_surface.py` | one outward run per design point (point source at the point), recorded on the outer table |
| 2 | `s2_place.py` | transparency map per point, `CapField`, and the pose search with `score_cap_pose` / `score_cap_pose_multi` (`objective="amplitude"`, central-hole `element_weight`) under clearance, ear, incidence and neck constraints |
| 3 | `s3_outward_caps.py` | outward runs from the points to the bowl elements of each pose (a 250 kHz phasor per point and element) |
| 4 | `s4_lens_inward.py` | lens designs (single focus, equal pressure, and the balanced design that maximises the sum of log focal pressures) and the full-wave focus through the skull, also with the bowl moved 2 mm or tilted 5 deg |
| 5 | `s5_metrics.py` | coverage of the target shape, with the brain peak taken at least 5 mm from bone |
| figs | `f0_shape.py`, `f2_f3_landscape_lens.py`, `f3m_lens_metrics.py`, `r1_napari_map.py` + `r1_compose.py` (napari, needs a display), `r4_atlas.py` | report figures |

`fw.py` wraps `skull_transparency.sim.launch_core` and the CUDA solver. The solver binary path and
the medium path at the top of the scripts must point to your installation. `_smooth_main.py` and
`_surface_render_main.py` used by the napari script are `skull_transparency.surface.smooth_on_surface`
and `skull_transparency.surface_render` from the main branch.
