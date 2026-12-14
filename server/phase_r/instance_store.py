# STAC-Builder — Phase R.8: canonical per-scene instance store (SQLite).
#
# THE single source of objects for Phase 2 (classification), Phase 3 (findings
# anchoring), Phase 5 (Q&A) and Phase 6 (reports). No parallel object structures.
#
# PROVENANCE: schema EXTENDS R3D's per-object stores
#   vendor/r3d/r3d/pipeline/stores/sqlite_store.py
#     scene_objects (:649), object_reconstructions (:657), object_points (:1288)
# Our extensions: masklet refs, vote/onion metrics, per-window OBB history,
# validation status, and vlm_proposed/tool_measured/human_validated provenance.
# numpy arrays are stored as float32 tobytes() blobs (R3D object_points convention).
#
# Hernán Barreto - Ingerop IN3 Session IV - STAC

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# docs/plan_determinismo.md point 118: `created_ns` used to be the wall clock, so scene_r.db —
# rebuilt on every projection — differed on every run. It is a column readers never consult;
# the record of WHEN a run happened lives in the stage's timing sidecars, not in a compared
# artifact. 0 = "no clock in this file" (the plan's own alternative).
CREATED_NS = 0


def _blob(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def _arr(b: bytes | None, shape) -> np.ndarray | None:
    if b is None:
        return None
    return np.frombuffer(b, dtype=np.float32).reshape(shape).copy()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS instances (
    instance_id   INTEGER PRIMARY KEY,
    label         TEXT NOT NULL,
    known         INTEGER DEFAULT 0,        -- maps to a known obra class
    source        TEXT DEFAULT 'autoprompt',
    confidence    REAL DEFAULT 0.0,
    status        TEXT DEFAULT 'proposed',  -- proposed | dubious | validated
    label_origin  TEXT DEFAULT 'vlm_proposed',
    n_views       INTEGER DEFAULT 0,
    first_frame   INTEGER,
    last_frame    INTEGER,
    scene_type    TEXT,
    created_ns    INTEGER
);
CREATE TABLE IF NOT EXISTS instance_points (
    instance_id INTEGER PRIMARY KEY,
    points_blob BLOB,                       -- float32 (N,3) world
    num_points  INTEGER DEFAULT 0,
    frame_ids_blob BLOB,                    -- int32 (N,) source frame per point
    entropy_blob   BLOB,                    -- float32 (N,) R.2 per-point vote entropy
    vote_share_blob BLOB                    -- float32 (N,) plurality fraction per point
);
CREATE TABLE IF NOT EXISTS vote_regions (
    region_key   TEXT PRIMARY KEY,          -- R.2 per-region entropy ("x_y_z" cell)
    mean_entropy REAL,
    n_points     INTEGER
);
CREATE TABLE IF NOT EXISTS instance_obb (
    instance_id   INTEGER,
    window_id     TEXT DEFAULT 'global',    -- per-window OBB (R.4) or 'global'
    obb_transform BLOB,                      -- float32 (4,4)
    obb_aabb      BLOB,                      -- float32 (6,)
    position      BLOB,                      -- float32 (3,)
    gravity       BLOB,                      -- float32 (3,) up used
    n_points      INTEGER DEFAULT 0,
    obb_origin    TEXT DEFAULT 'tool_measured',
    PRIMARY KEY (instance_id, window_id)
);
CREATE TABLE IF NOT EXISTS masklet_refs (
    instance_id INTEGER,
    frame_id    INTEGER,
    mask_key    TEXT,                        -- key into seg_masks.npz (f{frame}_o{obj})
    box_xywh    BLOB,                        -- float32 (4,) normalized xywh
    score       REAL,
    PRIMARY KEY (instance_id, frame_id)
);
CREATE TABLE IF NOT EXISTS vote_metrics (
    instance_id    INTEGER PRIMARY KEY,
    mean_entropy   REAL,                     -- R.2 vote entropy (misalignment)
    max_entropy    REAL,
    n_points       INTEGER
);
CREATE TABLE IF NOT EXISTS onion_metrics (
    instance_id  INTEGER,
    seam         TEXT DEFAULT 'global',      -- window seam "wa|wb" or 'global'
    bimodal      INTEGER DEFAULT 0,          -- R.3 GMM 2 vs 1 by BIC
    separation_m REAL DEFAULT 0.0,           -- distance between modes IN METRES
    bic_delta    REAL DEFAULT 0.0,
    heatmap_json TEXT,                       -- R.3 per-instance local heatmap
    PRIMARY KEY (instance_id, seam)
);
CREATE TABLE IF NOT EXISTS window_history (
    instance_id      INTEGER,
    window_id        TEXT,
    residual_applied INTEGER DEFAULT 0,
    PRIMARY KEY (instance_id, window_id)
);
CREATE TABLE IF NOT EXISTS instance_classification (
    instance_id   INTEGER PRIMARY KEY,   -- Phase 2 enrichment (no new objects)
    class_final    TEXT,
    material       TEXT,
    state          TEXT,
    notes          TEXT,
    confidence     REAL,
    conflict       INTEGER DEFAULT 0,     -- VLM class contradicts prompt label
    whitelist_eligible INTEGER DEFAULT 0, -- feeds R.5 whitelist for next iteration
    origin         TEXT DEFAULT 'vlm_proposed',
    best_frame     INTEGER
);
CREATE TABLE IF NOT EXISTS findings (
    finding_id    INTEGER PRIMARY KEY AUTOINCREMENT,   -- Phase 3
    instance_id   INTEGER,
    type          TEXT,
    severity      TEXT,
    description   TEXT,
    confidence    REAL,
    frame_id      INTEGER,
    box_xywh      BLOB,
    point3d       BLOB,
    status        TEXT DEFAULT 'proposed',
    origin        TEXT DEFAULT 'vlm_proposed',
    correlated_residual INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS scene_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS user_volumes (
    volume_id  INTEGER PRIMARY KEY AUTOINCREMENT,   -- user-placed evaluation boxes
    name       TEXT,
    center     BLOB,     -- (3,) world centre, metres
    size       BLOB,     -- (3,) full extents, metres
    yaw_deg    REAL DEFAULT 0.0,   -- rotation about the world up (Y) axis
    created_ns INTEGER
);
"""


from contextlib import contextmanager


@contextmanager
def store_on_local_disk(final_path, keep_existing: bool):
    """Work on ``scene_r.db`` on the pod's LOCAL disk and put it back in one sequential copy (USER 2026-11-12:
    "bien con el arreglo").

    /workspace is a network volume (MooseFS over FUSE): sqlite writes its pages there one by one, and its
    journal is checkpointed into the database page by page. pccr 2026-08-24's floor stage refreshed the
    geometry of 8,777 instances in one transaction — a 1.4 GB store, a 1.8 GB journal — and spent over half an
    hour writing it back. Here the store is a file in a fresh directory of the local disk
    (``tempfile.gettempdir()``): with ``keep_existing`` the current store is first checkpointed (its journal
    folded into it) and copied there; the caller works on that path and CLOSES its store; on a normal exit
    the file is copied next to the target, flushed, the target's stale ``-wal`` / ``-shm`` removed and the
    copy renamed over the target (atomic). On an exception nothing is copied back: the target is untouched.
    The content is the same — the same sqlite statements run on another disk."""
    import os
    import shutil
    import tempfile
    final_path = Path(final_path)
    tmpdir = Path(tempfile.mkdtemp(prefix="scene_r_"))
    local = tmpdir / final_path.name
    try:
        if keep_existing and final_path.exists():
            con = sqlite3.connect(str(final_path))
            try:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                con.close()
            shutil.copyfile(final_path, local)
        yield local
        for suf in ("-wal", "-shm"):
            if Path(str(local) + suf).exists():
                raise RuntimeError(f"{local.name}{suf} is still on the local disk — the store was not closed "
                                   f"before its copy back")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        part = final_path.with_name(final_path.name + ".part")
        shutil.copyfile(local, part)
        with open(part, "rb+") as fh:
            os.fsync(fh.fileno())
        for suf in ("-wal", "-shm"):
            Path(str(final_path) + suf).unlink(missing_ok=True)
        os.replace(part, final_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def read_instances(path) -> dict | None:
    """{instance_id: {"label", "points"}} of the store at ``path``, READ-ONLY (no schema script, no
    journal change, nothing written) — what the Instances list is taken from (USER 2026-11-13: "la
    lista debe ser tomada de la base de datos"). ``points`` is the object's point count as its global
    box records it. None when there is no store."""
    path = Path(path)
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT i.instance_id, i.label, o.n_points FROM instances i "
            "LEFT JOIN instance_obb o ON o.instance_id = i.instance_id AND o.window_id = 'global' "
            "ORDER BY i.instance_id").fetchall()
    finally:
        con.close()
    return {int(r[0]): {"label": r[1], "points": int(r[2] or 0)} for r in rows}


class InstanceStore:
    """SQLite-backed canonical instance store (one file per scene)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self._migrate()
        self.conn.commit()
        # A holder that STAYS OPEN (the chat, its tools process) keeps the write-ahead log alive: nobody is the
        # database's last connection, so SQLite never folds the log by itself. With this set — True, or a callable
        # asked at each write — a small interactive write is folded into the database file right after its commit
        # (USER 2026-12-14, a session whose download was refused over 41 kB the chat had left in the log: "que el
        # chat no deje estos problemas"). False: the pipeline's bulk writers, unchanged.
        self.fold_after_write = False

    def deferred_commits(self):
        """A context in which the per-call ``commit()`` of every writer is deferred to ONE commit at the
        exit (a rollback on an exception): the certification's in-place update wrote 454 instances with
        912 commits — 20 of its 30 s on pccr (2026-11-01) were sqlite committing, one point blob at a time."""
        from contextlib import contextmanager

        class _Deferred:
            """The connection with ``commit`` a no-op; everything else is the connection's."""

            def __init__(self, conn):
                self._conn = conn

            def commit(self):
                return None

            def __getattr__(self, name):
                return getattr(self._conn, name)

        @contextmanager
        def _ctx(store):
            real = store.conn
            store.conn = _Deferred(real)
            try:
                yield store
                real.commit()
            except BaseException:
                real.rollback()
                raise
            finally:
                store.conn = real
        return _ctx(self)

    def fold_journal(self) -> bool:
        """Fold the write-ahead log into the database file and EMPTY it (a TRUNCATE checkpoint — what SQLite does
        by itself when a database's last connection closes). True when the log is empty afterwards. Nothing is done
        inside an open transaction; when another connection is in the middle of a read or a write the log stays
        and is folded at the next write, or by whoever needs the file whole (the session's download does it itself).
        The database's content is the same before and after."""
        if self.conn.in_transaction:
            return False
        try:
            row = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except sqlite3.OperationalError:
            return False
        return bool(row) and int(row[0]) == 0

    def _small_write_done(self) -> None:
        """After the commit of a small interactive write (a note, a description, a volume): the log folded when
        this store's holder asked for it (``fold_after_write``)."""
        asked = self.fold_after_write
        if callable(asked):
            asked = asked()
        if asked:
            self.fold_journal()

    def _migrate(self) -> None:
        """Add columns introduced after a store was created (SQLite has no
        ADD COLUMN IF NOT EXISTS; existing scene .db files must keep working)."""
        wanted = {
            "instance_points": [("frame_ids_blob", "BLOB"), ("entropy_blob", "BLOB"),
                                ("vote_share_blob", "BLOB")],
            "onion_metrics": [("heatmap_json", "TEXT")],
        }
        for table, cols in wanted.items():
            have = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols:
                if name not in have:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

    # ── instances ───────────────────────────────────────────────────
    def upsert_instance(self, instance_id: int, label: str, *, known: bool = False,
                        source: str = "autoprompt", confidence: float = 0.0,
                        status: str = "proposed", n_views: int = 0,
                        first_frame: int | None = None, last_frame: int | None = None,
                        scene_type: str | None = None,
                        label_origin: str = "vlm_proposed") -> None:
        self.conn.execute(
            """INSERT INTO instances
               (instance_id,label,known,source,confidence,status,label_origin,
                n_views,first_frame,last_frame,scene_type,created_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(instance_id) DO UPDATE SET
                 label=excluded.label, known=excluded.known, source=excluded.source,
                 confidence=excluded.confidence, status=excluded.status,
                 label_origin=excluded.label_origin, n_views=excluded.n_views,
                 first_frame=excluded.first_frame, last_frame=excluded.last_frame,
                 scene_type=excluded.scene_type""",
            (instance_id, label, int(known), source, confidence, status, label_origin,
             n_views, first_frame, last_frame, scene_type, CREATED_NS),
        )
        self.conn.commit()

    def set_status(self, instance_id: int, status: str) -> None:
        self.conn.execute("UPDATE instances SET status=? WHERE instance_id=?",
                          (status, instance_id))
        self.conn.commit()

    # ── points / obb ────────────────────────────────────────────────
    def set_points(self, instance_id: int, points: np.ndarray,
                   frame_ids: np.ndarray | None = None) -> None:
        pts = np.asarray(points, np.float32).reshape(-1, 3)
        fb = (np.ascontiguousarray(frame_ids, np.int32).tobytes()
              if frame_ids is not None else None)
        self.conn.execute(
            "INSERT INTO instance_points (instance_id,points_blob,num_points,frame_ids_blob) "
            "VALUES (?,?,?,?) "
            "ON CONFLICT(instance_id) DO UPDATE SET points_blob=excluded.points_blob, "
            "num_points=excluded.num_points, frame_ids_blob=excluded.frame_ids_blob",
            (instance_id, _blob(pts), len(pts), fb))
        self.conn.commit()

    def get_points(self, instance_id: int) -> np.ndarray | None:
        row = self.conn.execute(
            "SELECT points_blob,num_points FROM instance_points WHERE instance_id=?",
            (instance_id,)).fetchone()
        if not row or row[0] is None:
            return None
        return _arr(row[0], (row[1], 3))

    def list_point_counts(self) -> dict[int, int]:
        """{instance_id: its number of points}, in ONE query — read from the objects' global boxes
        (instance_obb.n_points), a small table. NOT from instance_points: its count sits behind
        the points' blob in the row, and reaching it walks every blob's pages — the whole 1.7 GB
        of pccr 2026-08-24's store on a cold cache (found 2026-11-13: over two minutes)."""
        return {int(r[0]): int(r[1] or 0) for r in self.conn.execute(
            "SELECT instance_id,n_points FROM instance_obb WHERE window_id='global'")}

    def iter_points(self):
        """(instance_id, points) of every instance that has points, by instance id, from ONE
        query — get_points instance by instance was 1,360 queries and 17.5 s on pccr
        2026-08-31 (measured 2026-11-13) against 0.2 s."""
        for iid, blob, n in self.conn.execute(
                "SELECT instance_id,points_blob,num_points FROM instance_points "
                "ORDER BY instance_id"):
            if blob is None:
                continue
            yield int(iid), _arr(blob, (n, 3))

    def get_point_frames(self, instance_id: int) -> np.ndarray | None:
        """int32 (N,) source frame per stored point (R.2/R.3 per-window splits)."""
        row = self.conn.execute(
            "SELECT frame_ids_blob,num_points FROM instance_points WHERE instance_id=?",
            (instance_id,)).fetchone()
        if not row or row[0] is None:
            return None
        return np.frombuffer(row[0], dtype=np.int32).copy()

    def set_point_votes(self, instance_id: int, entropies: np.ndarray,
                        shares: np.ndarray) -> None:
        """Persist the R.2 per-point vote distribution summary (entropy +
        plurality share per point, aligned with the stored points)."""
        self.conn.execute(
            "UPDATE instance_points SET entropy_blob=?, vote_share_blob=? WHERE instance_id=?",
            (_blob(np.asarray(entropies, np.float32).reshape(-1)),
             _blob(np.asarray(shares, np.float32).reshape(-1)), instance_id))
        self.conn.commit()

    def get_point_votes(self, instance_id: int):
        row = self.conn.execute(
            "SELECT entropy_blob,vote_share_blob,num_points FROM instance_points "
            "WHERE instance_id=?", (instance_id,)).fetchone()
        if not row or row[0] is None:
            return None
        return (_arr(row[0], (row[2],)), _arr(row[1], (row[2],)))

    def set_vote_region(self, region_key: str, mean_entropy: float, n_points: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO vote_regions (region_key,mean_entropy,n_points) "
            "VALUES (?,?,?)", (region_key, mean_entropy, n_points))
        self.conn.commit()

    def list_vote_regions(self) -> list[dict]:
        return [{"region": r[0], "mean_entropy": r[1], "n_points": r[2]}
                for r in self.conn.execute(
                    "SELECT region_key,mean_entropy,n_points FROM vote_regions")]

    def set_obb(self, instance_id: int, transform: np.ndarray, aabb: np.ndarray,
               position: np.ndarray, *, window_id: str = "global",
               gravity: np.ndarray | None = None, n_points: int = 0,
               obb_origin: str = "tool_measured") -> None:
        g = np.asarray(gravity, np.float32) if gravity is not None else np.zeros(3, np.float32)
        self.conn.execute(
            """INSERT INTO instance_obb
               (instance_id,window_id,obb_transform,obb_aabb,position,gravity,n_points,obb_origin)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(instance_id,window_id) DO UPDATE SET
                 obb_transform=excluded.obb_transform, obb_aabb=excluded.obb_aabb,
                 position=excluded.position, gravity=excluded.gravity,
                 n_points=excluded.n_points, obb_origin=excluded.obb_origin""",
            (instance_id, window_id, _blob(np.asarray(transform)), _blob(np.asarray(aabb)),
             _blob(np.asarray(position)), _blob(g), n_points, obb_origin))
        self.conn.commit()

    def get_obb(self, instance_id: int, window_id: str = "global"):
        row = self.conn.execute(
            "SELECT obb_transform,obb_aabb,position FROM instance_obb "
            "WHERE instance_id=? AND window_id=?", (instance_id, window_id)).fetchone()
        if not row:
            return None
        return (_arr(row[0], (4, 4)), _arr(row[1], (6,)), _arr(row[2], (3,)))

    def list_obbs(self, window_id: str = "global") -> dict[int, tuple]:
        """Every instance's OBB of one window in ONE query: {instance_id: (T, aabb, pos)} —
        what a per-instance get_obb loop returns (8,777 queries on pccr 2408 were seconds of
        every chat answer)."""
        return {int(r[0]): (_arr(r[1], (4, 4)), _arr(r[2], (6,)), _arr(r[3], (3,)))
                for r in self.conn.execute(
                    "SELECT instance_id,obb_transform,obb_aabb,position FROM instance_obb "
                    "WHERE window_id=?", (window_id,))}

    def list_obb_windows(self, instance_id: int) -> list[str]:
        return [r[0] for r in self.conn.execute(
            "SELECT window_id FROM instance_obb WHERE instance_id=?", (instance_id,))]

    # ── masklets / metrics ──────────────────────────────────────────
    def add_masklet_ref(self, instance_id: int, frame_id: int, mask_key: str,
                       box_xywh: np.ndarray | None = None, score: float = 0.0) -> None:
        b = _blob(np.asarray(box_xywh)) if box_xywh is not None else None
        self.conn.execute(
            "INSERT OR REPLACE INTO masklet_refs (instance_id,frame_id,mask_key,box_xywh,score) "
            "VALUES (?,?,?,?,?)", (instance_id, frame_id, mask_key, b, score))
        self.conn.commit()

    def set_vote_metrics(self, instance_id: int, mean_entropy: float,
                       max_entropy: float, n_points: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO vote_metrics (instance_id,mean_entropy,max_entropy,n_points) "
            "VALUES (?,?,?,?)", (instance_id, mean_entropy, max_entropy, n_points))
        self.conn.commit()

    def set_onion_metric(self, instance_id: int, bimodal: bool, separation_m: float,
                       bic_delta: float, seam: str = "global",
                       heatmap_json: str | None = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO onion_metrics "
            "(instance_id,seam,bimodal,separation_m,bic_delta,heatmap_json) "
            "VALUES (?,?,?,?,?,?)",
            (instance_id, seam, int(bimodal), separation_m, bic_delta, heatmap_json))
        self.conn.commit()

    def list_onion_seams(self, instance_id: int | None = None) -> list[dict]:
        """All onion rows incl. per-seam entries (R.3 seam report)."""
        q = ("SELECT instance_id,seam,bimodal,separation_m,bic_delta,heatmap_json "
             "FROM onion_metrics")
        args: tuple = ()
        if instance_id is not None:
            q += " WHERE instance_id=?"; args = (instance_id,)
        return [{"instance_id": r[0], "seam": r[1], "bimodal": bool(r[2]),
                 "separation_m": r[3], "bic_delta": r[4],
                 "heatmap": r[5]} for r in self.conn.execute(q, args)]

    def set_window_history(self, instance_id: int, window_id: str,
                           residual_applied: bool = True) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO window_history (instance_id,window_id,residual_applied) "
            "VALUES (?,?,?)", (instance_id, window_id, int(residual_applied)))
        self.conn.commit()

    # ── Phase 2 classification ──────────────────────────────────────
    def set_classification(self, instance_id: int, *, class_final: str,
                          material: str = "", state: str = "", notes: str = "",
                          confidence: float = 0.0, conflict: bool = False,
                          whitelist_eligible: bool = False, best_frame: int | None = None,
                          origin: str = "vlm_proposed") -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO instance_classification
               (instance_id,class_final,material,state,notes,confidence,conflict,
                whitelist_eligible,origin,best_frame)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (instance_id, class_final, material, state, notes, confidence,
             int(conflict), int(whitelist_eligible), origin, best_frame))
        self.conn.commit()

    def get_classification(self, instance_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT class_final,material,state,notes,confidence,conflict,"
            "whitelist_eligible,origin,best_frame FROM instance_classification WHERE instance_id=?",
            (instance_id,)).fetchone()
        if not row:
            return None
        keys = ["class_final", "material", "state", "notes", "confidence", "conflict",
                "whitelist_eligible", "origin", "best_frame"]
        d = dict(zip(keys, row))
        d["conflict"] = bool(d["conflict"]); d["whitelist_eligible"] = bool(d["whitelist_eligible"])
        return d

    def list_classifications(self) -> dict[int, dict]:
        """Every instance's classification in ONE query: {instance_id: get_classification's
        dict}."""
        keys = ["class_final", "material", "state", "notes", "confidence", "conflict",
                "whitelist_eligible", "origin", "best_frame"]
        out: dict[int, dict] = {}
        for row in self.conn.execute(
                "SELECT instance_id,class_final,material,state,notes,confidence,conflict,"
                "whitelist_eligible,origin,best_frame FROM instance_classification"):
            d = dict(zip(keys, row[1:]))
            d["conflict"] = bool(d["conflict"]); d["whitelist_eligible"] = bool(d["whitelist_eligible"])
            out[int(row[0])] = d
        return out

    # ── Phase 3 findings ────────────────────────────────────────────
    def add_finding(self, *, instance_id: int | None, type: str, severity: str,
                   description: str, confidence: float, frame_id: int | None = None,
                   box_xywh=None, point3d=None, correlated_residual: bool = False,
                   status: str = "proposed", origin: str = "vlm_proposed") -> int:
        b = _blob(np.asarray(box_xywh)) if box_xywh is not None else None
        p = _blob(np.asarray(point3d)) if point3d is not None else None
        cur = self.conn.execute(
            """INSERT INTO findings
               (instance_id,type,severity,description,confidence,frame_id,box_xywh,
                point3d,status,origin,correlated_residual)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (instance_id, type, severity, description, confidence, frame_id, b, p,
             status, origin, int(correlated_residual)))
        self.conn.commit()
        return int(cur.lastrowid)

    def list_findings(self, instance_id: int | None = None) -> list[dict]:
        q = ("SELECT finding_id,instance_id,type,severity,description,confidence,"
             "frame_id,box_xywh,point3d,status,origin,correlated_residual FROM findings")
        args: tuple = ()
        if instance_id is not None:
            q += " WHERE instance_id=?"; args = (instance_id,)
        keys = ["finding_id", "instance_id", "type", "severity", "description",
                "confidence", "frame_id", "box_xywh", "point3d", "status", "origin",
                "correlated_residual"]
        out = []
        for r in self.conn.execute(q, args):
            d = dict(zip(keys, r))
            d["box_xywh"] = (_arr(d["box_xywh"], (4,)).tolist() if d["box_xywh"] else None)
            d["point3d"] = (_arr(d["point3d"], (3,)).tolist() if d["point3d"] else None)
            d["correlated_residual"] = bool(d["correlated_residual"])
            out.append(d)
        return out

    # ── user-defined evaluation volumes (UI + Q&A) ──────────────────
    def add_user_volume(self, name: str, center, size, yaw_deg: float = 0.0) -> int:
        cur = self.conn.execute(
            "INSERT INTO user_volumes (name,center,size,yaw_deg,created_ns) VALUES (?,?,?,?,?)",
            (name, _blob(np.asarray(center, np.float32)), _blob(np.asarray(size, np.float32)),
             float(yaw_deg), CREATED_NS))
        self.conn.commit()
        self._small_write_done()
        return int(cur.lastrowid)

    def get_user_volume(self, volume_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT volume_id,name,center,size,yaw_deg FROM user_volumes WHERE volume_id=?",
            (volume_id,)).fetchone()
        if not row:
            return None
        return {"volume_id": row[0], "name": row[1],
                "center": _arr(row[2], (3,)).tolist(), "size": _arr(row[3], (3,)).tolist(),
                "yaw_deg": row[4]}

    def list_user_volumes(self) -> list[dict]:
        out = []
        for row in self.conn.execute(
                "SELECT volume_id,name,center,size,yaw_deg FROM user_volumes ORDER BY volume_id"):
            out.append({"volume_id": row[0], "name": row[1],
                        "center": _arr(row[2], (3,)).tolist(),
                        "size": _arr(row[3], (3,)).tolist(), "yaw_deg": row[4]})
        return out

    def update_user_volume(self, volume_id: int, center=None, size=None,
                           yaw_deg=None, name=None) -> dict | None:
        """Partial update (gizmo edits: move/rotate/resize). Returns the
        updated row, or None when the volume does not exist."""
        v = self.get_user_volume(volume_id)
        if v is None:
            return None
        self.conn.execute(
            "UPDATE user_volumes SET name=?, center=?, size=?, yaw_deg=? "
            "WHERE volume_id=?",
            (name if name is not None else v["name"],
             _blob(np.asarray(center if center is not None else v["center"], np.float32)),
             _blob(np.asarray(size if size is not None else v["size"], np.float32)),
             float(yaw_deg) if yaw_deg is not None else float(v["yaw_deg"]),
             int(volume_id)))
        self.conn.commit()
        self._small_write_done()
        return self.get_user_volume(volume_id)

    def delete_user_volume(self, volume_id: int) -> None:
        self.conn.execute("DELETE FROM user_volumes WHERE volume_id=?", (volume_id,))
        self.conn.commit()
        self._small_write_done()

    def reconcile(self, keep_ids) -> dict:
        """Drop every instance the segmentation no longer has.

        The store is the canonical object list for the chat, the findings, the
        classification phase and the reports, and nothing ever removed from it
        (pccr 2026-09-20: a correction epoch dropped 22 instances and the db
        still answered 105 — ghosts with points and an OBB, in a place whose
        whole job is to say what exists). A full rebuild is not the answer: it
        deletes the db, and with it the findings, the volumes and the notes —
        which is exactly why `correction.invalidate` updates in place.

        So this removes only what ASSERTS THE OBJECT EXISTS AND WHERE IT IS.
        A finding is an OBSERVATION and survives: it keeps its 3-D anchor and
        loses its instance. Verdicts about an id (`instance_classification`)
        and the user's own volumes are never touched.
        """
        keep = {int(i) for i in keep_ids}
        have = {int(r[0]) for r in
                self.conn.execute("SELECT instance_id FROM instances")}
        gone = sorted(have - keep)
        if not gone:
            return {"removed": 0, "kept": len(have), "findings_orphaned": 0}
        qs = ",".join("?" * len(gone))
        args = [int(g) for g in gone]
        n_find = self.conn.execute(
            f"SELECT COUNT(*) FROM findings WHERE instance_id IN ({qs})",
            args).fetchone()[0]
        self.conn.execute(
            f"UPDATE findings SET instance_id=NULL WHERE instance_id IN ({qs})",
            args)
        for table in ("instances", "instance_points", "instance_obb",
                      "masklet_refs", "vote_metrics", "onion_metrics",
                      "window_history"):
            self.conn.execute(
                f"DELETE FROM {table} WHERE instance_id IN ({qs})", args)
        self.conn.commit()
        return {"removed": len(gone), "kept": len(keep & have),
                "findings_orphaned": int(n_find), "removed_ids": gone}

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO scene_meta (key,value) VALUES (?,?)",
                          (key, str(value)))
        self.conn.commit()
        self._small_write_done()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM scene_meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def list_meta(self, prefix: str) -> dict[str, str]:
        """Every scene_meta entry whose key starts with ``prefix``, in ONE query."""
        esc = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return {r[0]: r[1] for r in self.conn.execute(
            "SELECT key,value FROM scene_meta WHERE key LIKE ? ESCAPE '\\'", (esc + "%",))}

    # ── reads for downstream phases ─────────────────────────────────
    def list_instances(self, status: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT instance_id,label,known,source,confidence,status,label_origin,n_views,first_frame,last_frame,scene_type FROM instances"
        args: tuple = ()
        if status:
            q += " WHERE status=?"
            args = (status,)
        cols = ["instance_id", "label", "known", "source", "confidence", "status",
                "label_origin", "n_views", "first_frame", "last_frame", "scene_type"]
        return [dict(zip(cols, r)) for r in self.conn.execute(q, args)]

    def get_masklets(self, instance_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT frame_id,mask_key,box_xywh,score FROM masklet_refs WHERE instance_id=? ORDER BY frame_id",
            (instance_id,))
        return [{"frame_id": r[0], "mask_key": r[1],
                 "box_xywh": (_arr(r[2], (4,)).tolist() if r[2] else None), "score": r[3]}
                for r in rows]

    def get_metrics(self, instance_id: int) -> dict[str, Any]:
        v = self.conn.execute(
            "SELECT mean_entropy,max_entropy,n_points FROM vote_metrics WHERE instance_id=?",
            (instance_id,)).fetchone()
        o = self.conn.execute(
            "SELECT bimodal,separation_m,bic_delta FROM onion_metrics WHERE instance_id=? AND seam='global'",
            (instance_id,)).fetchone()
        return {
            "vote": {"mean_entropy": v[0], "max_entropy": v[1], "n_points": v[2]} if v else None,
            "onion": {"bimodal": bool(o[0]), "separation_m": o[1], "bic_delta": o[2]} if o else None,
        }

    def close(self) -> None:
        self.conn.close()
