"""F5's anchor tolerance WITHOUT F2 (USER 2026-11-22: "parala, y lanzala sin F2"; the rule of 2026-11-21 for the
pipeline without F2 — "ok, de acuerdo"): the relative tolerance of F5's position anchors is the tie's own error,
the median over the cube graph's seams of (the seam's residual / the distance it was measured at), written as
``output/gauge.json`` in the shape F5 reads (applied_instrument, sigma_by_instrument) before the chain runs.

A SESSION OF ONE CUBE (USER 2026-12-14, on a 60-keyframe video whose reconstruction stopped here: "nunca debe
fallar" / "resolverlo aunque haya un solo cubo, si entra no tenemos que generar más cubos al pedo") has no cube
seam. Its tolerance is the same measure — the same cameras reconstructed twice, what is left over the distance
they span — taken from what the session did measure, in this order:

* ``walk_seams``: the I3 walk's own seams (intake/walk.json) — each DA3 window against the chain on the keyframes
  they share: their median centre disagreement over the span of those keyframes; the median over the seams;
* ``cube_against_walk``: one I3 window too, so no seam anywhere — the cube's cameras fitted onto the walk's with
  one similarity: the median of what is left over the walk's span.

Imported by the chain runner only (precision.runner.run_chain), never by a step: it enters no step's code stamp.
The document says that F2 did not run and where the tolerance comes from."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

INSTRUMENT = "tie_seams"
WALK_INSTRUMENT = "walk_seams"
CUBE_WALK_INSTRUMENT = "cube_against_walk"


class TieToleranceError(RuntimeError):
    pass


def _cube_count(output_dir: Path) -> int:
    """How many cubes the cube run placed (maplong_run/chunk_sim3.json: one keyframe range per cube)."""
    p = Path(output_dir) / "maplong_run" / "chunk_sim3.json"
    if not p.is_file():
        raise TieToleranceError(f"{p} is missing — the cube run did not finish: nothing says how many cubes the "
                                f"session has, so nothing says where F5's anchor tolerance comes from")
    return len(json.loads(p.read_text()).get("chunk_indices") or [])


def _walk(output_dir: Path) -> dict:
    p = Path(output_dir).parent / "intake" / "walk.json"
    if not p.is_file():
        raise TieToleranceError(f"{p} is missing — a session of one cube takes F5's anchor tolerance from the I3 walk")
    return json.loads(p.read_text())


def _walk_centres(walk: dict) -> Dict[int, np.ndarray]:
    return {int(c["frame"]): np.asarray(c["c2w"], np.float64).reshape(3, 4)[:, 3] for c in walk["chainage"]}


def _walk_seam_rows(walk: dict) -> List[dict]:
    """One row per I3 seam: the shared keyframes' median centre disagreement over the span they cover (the walk's
    own definition of that span: first shared camera to last, in the chain)."""
    centres = _walk_centres(walk)
    frames = sorted(centres)
    windows = walk["windows"]
    rows, reached = [], int(windows[0]["frames"][1])
    for seam in walk.get("seams") or []:
        k = int(seam["window"])
        lo, hi = (int(v) for v in windows[k]["frames"])
        shared = [f for f in frames if lo <= f <= min(reached, hi)]
        reached = max(reached, hi)
        if len(shared) != int(seam["n_shared"]):
            raise TieToleranceError(f"intake/walk.json: window {k} shares {seam['n_shared']} keyframe(s) with the "
                                    f"chain and its frame range gives {len(shared)} — the walk's seams cannot be read")
        span = float(np.linalg.norm(centres[shared[-1]] - centres[shared[0]]))
        if span > 0.0:
            res = float(seam["centre_disagreement_median_m"])
            rows.append({"window": k, "shared_keyframes": len(shared), "residual_m": res, "lever_m": span,
                         "relative": res / span})
    return rows


def _cube_against_walk_row(output_dir: Path, walk: dict) -> dict:
    """The one cube's cameras onto the walk's with ONE similarity: the median of what is left, over the walk's span."""
    from precision.epoch0_cloud import similarity_umeyama
    run = Path(output_dir) / "maplong_run"
    poses_p, list_p = run / "camera_poses.txt", run / "frame_list.json"
    for p in (poses_p, list_p):
        if not p.is_file():
            raise TieToleranceError(f"{p} is missing — the one cube's cameras, read against the I3 walk")
    poses = np.loadtxt(poses_p).reshape(-1, 4, 4)
    names = json.loads(list_p.read_text())
    if len(names) != len(poses):
        raise TieToleranceError(f"{poses_p} ({len(poses)}) and {list_p} ({len(names)}) disagree")
    cube = {int(Path(n).stem): poses[i][:3, 3] for i, n in enumerate(names)}
    centres = _walk_centres(walk)
    common = sorted(set(cube) & set(centres))
    if len(common) < 3:
        raise TieToleranceError(f"the cube and the I3 walk share {len(common)} keyframe(s): fewer than the three a "
                                f"similarity leaves a residual on — not enough to reconstruct")
    src = np.array([cube[f] for f in common])
    dst = np.array([centres[f] for f in common])
    s, R, t = similarity_umeyama(src, dst)
    res = float(np.median(np.linalg.norm(s * (src @ R.T) + t - dst, axis=1)))
    span = float(np.linalg.norm(dst[-1] - dst[0]))
    if not (span > 0.0 and res > 0.0 and np.isfinite(res)):
        raise TieToleranceError(f"the cube against the I3 walk: residual {res} m over a span of {span} m — the camera "
                                f"did not move: not enough to reconstruct")
    return {"shared_keyframes": len(common), "residual_m": res, "lever_m": span, "relative": res / span,
            "scale_walk_over_cube": float(s)}


def _one_cube_tolerance(output_dir: Path) -> dict:
    walk = _walk(output_dir)
    rows = _walk_seam_rows(walk)
    if rows:
        inst, version = WALK_INSTRUMENT, "walk_seams_1"
        note = ("F2 did not run (reconstruction.precision.gauge.enabled: false) and the session is ONE cube: no cube "
                "seam. F5's anchor tolerance is the I3 walk's own error: the median over its seams of (the shared "
                "keyframes' median centre disagreement / the span they cover).")
    else:
        rows = [_cube_against_walk_row(output_dir, walk)]
        inst, version = CUBE_WALK_INSTRUMENT, "cube_against_walk_1"
        note = ("F2 did not run (reconstruction.precision.gauge.enabled: false) and the session is ONE cube and ONE "
                "I3 window: no seam anywhere. F5's anchor tolerance is the cube's cameras against the walk's, fitted "
                "with one similarity: the median of what is left / the walk's span.")
    sigma = float(np.median([r["relative"] for r in rows]))
    return {"version": version, "provenance": "tool_measured", "note": note,
            "applied_instrument": inst, "sigma_by_instrument": {inst: sigma}, "seams": rows}


def tolerance_from_seams(output_dir: Path) -> dict:
    """The document: every seam (residual, lever, relative) and their median as the instrument's sigma."""
    cg_path = Path(output_dir) / "maplong_run" / "chunk_graph.json"
    cg = json.loads(cg_path.read_text()) if cg_path.is_file() else None
    rows = [{"seam": [int(e["b"]), int(e["a"])], "residual_m": float(e["sigma_m"]), "lever_m": float(e["lever_m"]),
             "relative": float(e["sigma_m"]) / float(e["lever_m"])} for e in (cg or {}).get("seams") or []
            if float(e.get("lever_m", 0.0)) > 0.0]
    if not rows:
        n_cubes = _cube_count(output_dir)
        if n_cubes == 1:
            return _one_cube_tolerance(output_dir)
        raise TieToleranceError(f"the session has {n_cubes} cubes and "
                                + (f"{cg_path} is missing" if cg is None else "its cube graph holds no seam")
                                + " — without F2 the tolerance of F5's anchors is the tie's seams'")
    sigma = float(np.median([r["relative"] for r in rows]))
    return {"version": "tie_seams_1", "provenance": "tool_measured",
            "note": "F2 did not run (reconstruction.precision.gauge.enabled: false). F5's anchor tolerance is the "
                    "tie's own error: the median over the seams of (residual / the distance it was measured at).",
            "applied_instrument": INSTRUMENT, "sigma_by_instrument": {INSTRUMENT: sigma}, "seams": rows}


def _row_text(inst: str, r: dict) -> str:
    what = {INSTRUMENT: lambda: f"{r['seam'][0]}<->{r['seam'][1]}", WALK_INSTRUMENT: lambda: f"window {r['window']}",
            CUBE_WALK_INSTRUMENT: lambda: f"{r['shared_keyframes']} keyframes"}[inst]()
    return f"{what} {r['residual_m'] * 100:.1f} cm at {r['lever_m']:.2f} m = {r['relative'] * 100:.1f} %"


def write_tolerance_from_seams(output_dir: Path, log: Callable = print) -> float:
    """output/gauge.json from the seams — rewritten only when its content changes (the steps that read it keep their
    stamps on a resume)."""
    from intake.quality import _write_json_atomic
    doc = tolerance_from_seams(output_dir)
    p = Path(output_dir) / "gauge.json"
    old = None
    if p.is_file():
        try:
            old = json.loads(p.read_text())
        except ValueError:
            old = None
    if old != doc:
        _write_json_atomic(p, doc)
    inst = doc["applied_instrument"]
    rows, sigma = doc["seams"], doc["sigma_by_instrument"][inst]
    source = {INSTRUMENT: f"the tie's {len(rows)} seam(s)",
              WALK_INSTRUMENT: f"the I3 walk's {len(rows)} seam(s) (the session is one cube)",
              CUBE_WALK_INSTRUMENT: "the cube's cameras against the I3 walk's (the session is one cube and one "
                                    "I3 window)"}[inst]
    log(f"[tie-tolerance] F2 off: F5's anchor tolerance from {source}: " + ", ".join(_row_text(inst, r) for r in rows)
        + f" → median {sigma * 100:.2f} % → output/gauge.json" + ("" if old != doc else " (unchanged)"))
    return sigma
