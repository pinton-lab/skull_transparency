"""Frame transforms of a scoring data pack (frames.json).

The maps of a pack are stored in the simulation frame q (mm). `frames.json` holds the 4 x 4 transforms between q and the
subject's anatomical frame (ACPC: RAS, mm, origin at the anterior commissure), `q_to_acpc` and `acpc_to_q`. Directions use
the linear parts, normalised. Any other key of the file is ignored here."""
import os, json
import numpy as np

_ROOT = None
_F = None


def use_root(root):
    """folder holding frames.json (set by load_target to the pack it reads from)"""
    global _ROOT, _F
    if root and root != _ROOT and os.path.exists(os.path.join(root, 'frames.json')):
        _ROOT = root; _F = None


def _load():
    global _F
    if _F is None:
        if not _ROOT:
            raise FileNotFoundError('frames.json not found: load a target from a data pack first, or call frames.use_root(<pack>)')
        d = json.load(open(os.path.join(_ROOT, 'frames.json')))
        _F = {k: np.array(d[k], float) for k in ('q_to_acpc', 'acpc_to_q')}
    return _F


def _ap(M, p): return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]
def _dir(M, v): v = M[:3, :3] @ np.asarray(v, float); return v / np.linalg.norm(v)


def acpc2q(p): return _ap(_load()['acpc_to_q'], p)
def q2acpc(q): return _ap(_load()['q_to_acpc'], q)
def dacpc2q(v): return _dir(_load()['acpc_to_q'], v)
def dq2acpc(v): return _dir(_load()['q_to_acpc'], v)
