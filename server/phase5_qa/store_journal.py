"""The chat leaves nothing pending in a session's store.

USER 2026-12-14 — the download of a session was refused ("scene_r.db-wal holds changes not yet written into its
database (41232 bytes)") an hour after a question to the chat: "que el chat no deje estos problemas" / "que no
vuelva a pasar que el chat deje esos problemas, no esta bien".

The store is a SQLite database in write-ahead mode. The chat and its tools process keep it OPEN between questions,
so nobody is ever the database's last connection and SQLite never folds the log into the file by itself: a note, a
cached description or a volume written by the chat stayed in ``scene_r.db-wal`` until the backend restarted. A store
opened through :func:`keep_folded` folds its log right after each of those writes
(``InstanceStore.fold_after_write``) — and at its opening, when an earlier holder left one.

NOT WHILE THE SESSION IS BEING DOWNLOADED: the download reads the files as its manifest listed them and a file that
changes under it ends it. A write of the chat then stays in the log (the ZIP being read holds the store as it was
when it was asked for) and is folded at the chat's next write after it, or by the next download itself."""
from __future__ import annotations

from pathlib import Path


def fold_allowed(store_path) -> bool:
    """False while the session that holds ``store_path`` is being downloaded as a ZIP."""
    try:
        import session_archive_api
    except ImportError:                 # (a process without the archive's routes: nothing is being downloaded from it)
        return True
    return not session_archive_api.reading_path(store_path)


def keep_folded(store, store_path):
    """``store`` (an InstanceStore of ``store_path``) as the chat holds it: each small write folded after its commit,
    and the log an earlier holder left folded now."""
    store.fold_after_write = lambda: fold_allowed(store_path)
    wal = Path(str(store_path) + "-wal")
    try:
        pending = wal.stat().st_size > 0
    except FileNotFoundError:
        pending = False
    if pending and fold_allowed(store_path):
        store.fold_journal()
    return store
