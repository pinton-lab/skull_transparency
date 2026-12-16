"""skull_transparency.matrix_probe: pose scoring of a 140 x 64 element matrix probe on the head, from full-wave reciprocity maps.

A data pack holds, per target, the transmission and delay maps on the scalp (field files), the frame transforms and the scoring
settings. A pose (contact point, beam direction, array axis) is scored against one or several targets by looking up each
element on the maps: gain with ideal correction G_corr, uncorrected gains, coverage, face-to-scalp gap, air, window fraction and
the per-element delay map. `element_delays` returns the transmit delays of a pose for programming the probe. numpy and scipy only; torch is optional for the batched search. See docs/matrix_probe.md."""
from .field import TargetField, load_target, available
from .pose import Pose, seat, move, orient, decompose
from .scoring import Settings, score, relative, coherence, directivity, CONSTRAINTS
from .reference import reference, own_best, library, library_pose
from .delays import element_delays, save_delays
from . import frames
