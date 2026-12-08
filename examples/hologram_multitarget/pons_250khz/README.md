# Pons case study at 250 kHz (hologram, several targets)

These are the scripts behind the 250 kHz case study in the collaborator report of December 2026. They
place a focused bowl with a phase-only lens over a pons target volume, design the lens, and check
the focus through the skull with the full-wave solver. They run on the lab's Halle skull CT and MNI
frame, whose paths are lab-internal, so treat them as a template for your own CT and transducer.

| Step | Script | What it does |
|---|---|---|
| 0 | `s0_medium_targets.py` | 1 mm medium (4x4x4 block mean of the 0.25 mm speed map, 6.2 points per wavelength at 250 kHz, 30 mm water pad), seven pons points (centre and +-8 mm along each axis), outer-table surface recorders |
| 1 | `s1_outward_surface.py` | one outward run per point (point source at the target), recorded on the outer table |
| 2 | `s2_place.py` | transparency map per point, `CapField`, and the pose search with `score_cap_pose` / `score_cap_pose_multi` (`objective="amplitude"`, central-hole `element_weight`) under clearance, ear, incidence and neck constraints |
| 3 | `s3_outward_caps.py` | outward runs from the points to the bowl elements of each pose (the lens design data, a 250 kHz phasor per point and element) |
| 4 | `s4_lens_inward.py` | lens design (single focus, equal pressure, and the balanced design that maximises the sum of log focal pressures) and the full-wave focus through the skull, also with the bowl moved 2 mm or tilted 5 deg |
| 5 | `s5_metrics.py` | focal metrics in an 8 mm tumour sphere |

`fw.py` wraps `skull_transparency.sim.launch_core` and the CUDA solver. The solver binary path and
the medium path at the top of the scripts must point to your installation.
