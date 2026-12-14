"""No F2 (USER 2026-11-22: "parala, y lanzala sin F2"): the chain without f2_gauge only when the switch is off, and
F5's anchor tolerance from the tie's seams (the median of residual / lever) written as the gauge.json F5 reads."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from precision.config import load_precision_config
from precision.runner import chain_steps
from precision import tie_tolerance as TT

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_the_chain_drops_f2_only_when_it_is_switched_off():
    raw = yaml.safe_load(CONFIG.read_text())
    assert raw["reconstruction"]["precision"]["gauge"]["enabled"] is False     # the main pipeline (USER 2026-11-23)
    on_raw, off_raw, absent_raw = copy.deepcopy(raw), copy.deepcopy(raw), copy.deepcopy(raw)
    on_raw["reconstruction"]["precision"]["gauge"]["enabled"] = True
    off_raw["reconstruction"]["precision"]["gauge"]["enabled"] = False
    del absent_raw["reconstruction"]["precision"]["gauge"]["enabled"]          # a session frozen before the key
    on = [s.key for s in chain_steps(load_precision_config(on_raw))]
    off = [s.key for s in chain_steps(load_precision_config(off_raw))]
    absent = [s.key for s in chain_steps(load_precision_config(absent_raw))]
    assert "f2_gauge" in on and absent == on
    assert off == [k for k in on if k != "f2_gauge"]


def test_the_tolerance_is_the_median_of_the_seams_relative_errors(tmp_path):
    (tmp_path / "maplong_run").mkdir()
    seams = [{"a": 1, "b": 0, "sigma_m": 0.03, "lever_m": 2.0}, {"a": 2, "b": 1, "sigma_m": 0.04, "lever_m": 1.0},
             {"a": 3, "b": 2, "sigma_m": 0.02, "lever_m": 1.0}]
    (tmp_path / "maplong_run" / "chunk_graph.json").write_text(json.dumps({"seams": seams}))
    sigma = TT.write_tolerance_from_seams(tmp_path, log=lambda m: None)
    assert sigma == pytest.approx(0.02)                 # relative 0.015, 0.04, 0.02 → median 0.02
    doc = json.loads((tmp_path / "gauge.json").read_text())
    assert doc["applied_instrument"] == TT.INSTRUMENT
    assert doc["sigma_by_instrument"][doc["applied_instrument"]] == pytest.approx(0.02)
    mtime = (tmp_path / "gauge.json").stat().st_mtime_ns
    TT.write_tolerance_from_seams(tmp_path, log=lambda m: None)        # unchanged content: not rewritten
    assert (tmp_path / "gauge.json").stat().st_mtime_ns == mtime


def _one_cube_session(tmp_path, n_windows):
    """A session of ONE cube: 9 keyframes on a line, 0.1 m apart; its I3 walk in `n_windows` windows."""
    import numpy as np
    out = tmp_path / "output"
    (out / "maplong_run").mkdir(parents=True)
    (tmp_path / "intake").mkdir()
    (out / "maplong_run" / "chunk_sim3.json").write_text(json.dumps({"chunk_indices": [[0, 9]], "sim3": []}))
    frames = [8 * i for i in range(9)]
    chainage = [{"frame": f, "chainage_m": 0.1 * i, "c2w": [1, 0, 0, 0.1 * i, 0, 1, 0, 0, 0, 0, 1, 0]}
                for i, f in enumerate(frames)]
    if n_windows == 3:              # windows of 5 keyframes sharing 3, then 2: spans 0.2 m and 0.1 m
        windows = [{"frames": [0, 32]}, {"frames": [16, 48]}, {"frames": [40, 64]}]
        seams = [{"window": 1, "n_shared": 3, "centre_disagreement_median_m": 0.004},
                 {"window": 2, "n_shared": 2, "centre_disagreement_median_m": 0.001}]
    else:
        windows, seams = [{"frames": [0, 64]}], []
    (tmp_path / "intake" / "walk.json").write_text(json.dumps({"chainage": chainage, "windows": windows,
                                                                "seams": seams}))
    return out, frames, np.array([[0.1 * i, 0.0, 0.0] for i in range(9)])


def test_one_cube_takes_its_tolerance_from_the_walks_seams(tmp_path):
    """USER 2026-12-14 ("nunca debe fallar … resolverlo aunque haya un solo cubo"): no cube seam, so the I3 walk's
    seams — the shared keyframes' median disagreement over the span they cover."""
    out, _, _ = _one_cube_session(tmp_path, n_windows=3)
    sigma = TT.write_tolerance_from_seams(out, log=lambda m: None)
    assert sigma == pytest.approx(0.015)                # 0.004 / 0.2 = 0.02 and 0.001 / 0.1 = 0.01 → median 0.015
    doc = json.loads((out / "gauge.json").read_text())
    assert doc["applied_instrument"] == TT.WALK_INSTRUMENT and doc["provenance"] == "tool_measured"
    assert [r["lever_m"] for r in doc["seams"]] == pytest.approx([0.2, 0.1])
    assert doc["sigma_by_instrument"][TT.WALK_INSTRUMENT] == pytest.approx(0.015)
    mtime = (out / "gauge.json").stat().st_mtime_ns
    TT.write_tolerance_from_seams(out, log=lambda m: None)             # unchanged content: not rewritten
    assert (out / "gauge.json").stat().st_mtime_ns == mtime
    (out / "maplong_run" / "chunk_graph.json").write_text(json.dumps({"seams": []}))   # a graph with no seam: the same
    assert TT.tolerance_from_seams(out) == doc


def test_one_cube_and_one_walk_window_reads_the_cube_against_the_walk(tmp_path):
    """No seam anywhere: the cube's cameras fitted onto the walk's with one similarity, what is left over the span."""
    import numpy as np
    out, frames, walk_xyz = _one_cube_session(tmp_path, n_windows=1)
    rng = np.random.default_rng(7)
    noisy = walk_xyz + rng.normal(0.0, 0.002, walk_xyz.shape)
    ang = 0.7                                           # the cube lives in its own frame: turned, scaled, shifted
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    cube_xyz = 2.5 * (noisy @ Rz.T) + np.array([3.0, -1.0, 0.5])
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    poses[:, :3, 3] = cube_xyz
    np.savetxt(out / "maplong_run" / "camera_poses.txt", poses.reshape(len(frames), 16))
    (out / "maplong_run" / "frame_list.json").write_text(json.dumps([f"{f:06d}.jpg" for f in frames]))
    from precision.epoch0_cloud import similarity_umeyama
    s, R, t = similarity_umeyama(cube_xyz, walk_xyz)
    want = float(np.median(np.linalg.norm(s * (cube_xyz @ R.T) + t - walk_xyz, axis=1))) / 0.8
    sigma = TT.write_tolerance_from_seams(out, log=lambda m: None)
    assert sigma == pytest.approx(want) and 0.0005 < sigma < 0.01      # millimetres over 0.8 m
    doc = json.loads((out / "gauge.json").read_text())
    assert doc["applied_instrument"] == TT.CUBE_WALK_INSTRUMENT
    assert doc["seams"][0]["scale_walk_over_cube"] == pytest.approx(1 / 2.5, rel=0.05)
    assert doc["seams"][0]["shared_keyframes"] == 9


def test_what_cannot_be_measured_is_named(tmp_path):
    out, _, _ = _one_cube_session(tmp_path, n_windows=3)
    cs = out / "maplong_run" / "chunk_sim3.json"
    cs.write_text(json.dumps({"chunk_indices": [[0, 5], [4, 9]], "sim3": []}))
    with pytest.raises(TT.TieToleranceError, match="2 cubes"):        # several cubes and no seam: the tie is missing
        TT.tolerance_from_seams(out)
    cs.unlink()
    with pytest.raises(TT.TieToleranceError, match="chunk_sim3.json"):   # the cube run did not finish
        TT.tolerance_from_seams(out)
    cs.write_text(json.dumps({"chunk_indices": [[0, 9]], "sim3": []}))
    (tmp_path / "intake" / "walk.json").unlink()
    with pytest.raises(TT.TieToleranceError, match="walk.json"):
        TT.tolerance_from_seams(out)
