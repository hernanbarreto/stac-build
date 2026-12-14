"""The chat leaves nothing pending in a session's store (USER 2026-12-14, a download refused over 41 kB the chat had
written an hour before: "que el chat no deje estos problemas" / "que no vuelva a pasar")."""
from pathlib import Path

from phase_r.instance_store import InstanceStore
from phase5_qa.store_journal import fold_allowed, keep_folded


def _wal(sp) -> int:
    p = Path(str(sp) + "-wal")
    return p.stat().st_size if p.exists() else 0


def test_a_store_that_stays_open_folds_each_small_write(tmp_path):
    sp = tmp_path / "scene_r.db"
    holder = InstanceStore(sp)                                    # the tools process: open for as long as the chat lives
    chat = InstanceStore(sp)
    try:
        chat.set_meta("chat_notes", "x" * 5000)
        assert _wal(sp) > 0                                       # as it was: the write stays in the log
        keep_folded(chat, sp)                                     # the chat's way: what was left is folded at once …
        assert _wal(sp) == 0
        chat.set_meta("scene_description", "y" * 5000)            # … and every small write after its commit
        assert _wal(sp) == 0
        vid = chat.add_user_volume("box", [0, 0, 0], [1, 1, 1])
        assert _wal(sp) == 0
        chat.update_user_volume(vid, center=[1, 0, 0])
        assert _wal(sp) == 0
        chat.delete_user_volume(vid)
        assert _wal(sp) == 0
        assert holder.get_meta("scene_description") == "y" * 5000 and holder.list_user_volumes() == []
        with chat.deferred_commits():                             # inside a transaction nothing is folded, nothing fails
            chat.set_meta("a", "b")
        assert holder.get_meta("a") == "b"
        plain = InstanceStore(sp)                                 # a store nobody asked to fold (the pipeline's): unchanged
        plain.set_meta("c", "d" * 5000)
        assert plain.fold_after_write is False and _wal(sp) > 0
        assert plain.fold_journal() is True and _wal(sp) == 0
        plain.close()
    finally:
        chat.close()
        holder.close()


def test_nothing_is_folded_while_the_session_is_downloaded(tmp_path, monkeypatch):
    import session_archive_api as R
    projects = tmp_path / "projects"
    sp = projects / "site_a" / "scans" / "2026-01-02" / "src_default" / "output" / "scene_r.db"
    monkeypatch.setattr(R, "_projects_dir", projects)
    monkeypatch.setattr(R, "_READING", {"site_a": 1})
    holder = InstanceStore(sp)
    chat = keep_folded(InstanceStore(sp), sp)
    try:
        assert fold_allowed(sp) is False
        chat.set_meta("chat_notes", "x" * 5000)
        assert _wal(sp) > 0                                       # the files stay as the download listed them
        R._READING.clear()
        assert fold_allowed(sp) is True
        chat.set_meta("more", "y")                                # the next write after it folds both
        assert _wal(sp) == 0 and holder.get_meta("chat_notes") == "x" * 5000
    finally:
        chat.close()
        holder.close()
