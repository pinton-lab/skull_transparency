"""CLI glue. `prepare` runs end-to-end on a synthetic skull (no GPU, pytest tmp); the
parser/loaders are exercised directly. `place` needs a post-solve bundle and is covered
by the library tests."""
import json

import numpy as np
import pytest

from skull_transparency import cli, TransducerSpec


def _bone_ball_npy(path, n=60, c0=30.0, r=16.0):
    ii, jj, kk = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    d = np.sqrt((ii - c0) ** 2 + (jj - c0) ** 2 + (kk - c0) ** 2)
    np.save(path, np.where(d < r, 2900.0, 1540.0).astype(np.float32))


def test_parse_vec():
    assert np.allclose(cli._parse_vec("1,2,3"), [1, 2, 3])
    assert np.allclose(cli._parse_vec("0 0 1"), [0, 0, 1])


def test_load_transducer_preset_and_plain(tmp_path):
    s = cli._load_transducer('{"preset": "ctx500", "f0_hz": 500000, "ppw": 6}')
    assert isinstance(s, TransducerSpec) and s.geometry == "annular"
    p = tmp_path / "t.json"
    p.write_text('{"f0_hz": 1000000, "geometry": "bowl", "roc_mm": 60, "aperture_mm": 30, "ppw": 5.5}')
    s2 = cli._load_transducer(str(p))
    assert s2.geometry == "bowl" and s2.roc_mm == 60


def test_prepare_writes_sim_tree(tmp_path):
    cmap = tmp_path / "c.npy"
    _bone_ball_npy(cmap)
    affine = tmp_path / "A.npy"
    np.save(affine, np.eye(4))
    spec = tmp_path / "t.json"
    spec.write_text('{"f0_hz": 250000, "geometry": "bowl", "roc_mm": 10, "aperture_mm": 8, "ppw": 2}')
    out = tmp_path / "run"

    rc = cli.main(["prepare", "--c-map", str(cmap), "--affine", str(affine),
                   "--target", "30,30,30", "--transducer", str(spec), "--approach", "0,0,1",
                   "--standoff-mm", "5", "--surround-mm", "20", "--out", str(out)])
    assert rc == 0
    meta = json.loads((out / "meta.json").read_text())
    assert (out / "c.f32").exists() and (out / "array_coords.i32").exists()
    assert (out / "registration.json").exists()
    assert meta["n_array"] > 0 and meta["F0"] == 250000


def test_prepare_requires_args():
    with pytest.raises(SystemExit):                       # argparse: missing required options
        cli.main(["prepare"])


def test_load_transducer_missing_file_errors():
    # a path-looking arg that doesn't exist (and isn't inline JSON) gives a clear error,
    # not a confusing json.loads failure on the path string itself.
    with pytest.raises(SystemExit):
        cli._load_transducer("does_not_exist.json")


def test_leading_minus_coordinates_parse():
    # 'OPT -4,24,28' (space form): argparse reads the leading-minus value as a new flag;
    # _merge_coord_args folds it into the immune 'OPT=-4,24,28' form so both spellings work.
    argv = cli._merge_coord_args(["prepare", "--c-map", "c.npy", "--center",
                                  "--center-mm", "-4.00,24.00,28.00",
                                  "--transducer", "t.json", "--out", "run"])
    args = cli.build_parser().parse_args(argv)
    assert args.center_mm == "-4.00,24.00,28.00"

    argv = cli._merge_coord_args(["prepare", "--c-map", "c.npy",
                                  "--target", "-12,-57,-34", "--approach", "0,0,1",
                                  "--transducer", "t.json", "--out", "run"])
    args = cli.build_parser().parse_args(argv)
    assert args.target == "-12,-57,-34"

    # a genuinely missing value (next token is another flag) must still error, not merge
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(cli._merge_coord_args(
            ["prepare", "--c-map", "c.npy", "--center-mm", "--transducer", "t.json"]))


def test_explore_report_subcommands_exist():
    # the notebook's take-home section points users at these two consumer commands
    p = cli.build_parser()
    a = p.parse_args(["explore", "--target", "dACC_left", "--no-viewer"])
    assert a.func is cli._cmd_explore and a.target == "dACC_left"
    a = p.parse_args(["explore", "--list-targets"])
    assert a.list_targets
    a = p.parse_args(["report", "--bundle", "b", "--out", "r.html"])
    assert a.func is cli._cmd_report and a.out == "r.html"
    with pytest.raises(SystemExit):          # --target and --bundle are exclusive
        p.parse_args(["explore", "--target", "x", "--bundle", "y"])


def test_place_outer_table_flag(tmp_path):
    pytest.importorskip("skimage")
    import skull_transparency as st
    b = st.make_synthetic_bundle(tmp_path / "b")
    rc = cli.main(["place", "--bundle", str(b), "--out", str(tmp_path / "r"), "--outer-table"])
    assert rc == 0 and (tmp_path / "r" / "placement.json").exists()
