"""An IFC uploaded IN PARTS — with a place the page can always ask "how much of it do you have?".

USER 2026-12-14, uploading a 179 MB IFC over a hotel's wifi (45 kB/s) to a page that said nothing for an hour, so he
sent it twice: "deberia indicar si sube si no sube, si hay error, por que porcentaje va" / "agrega todo lo que
corresponde a una aplicacion de este nivel" / "lo quiero subir yo, y que me indique correctamente el sistema si se
esta subiendo, si hay errores, etc, el estado".

The one-request upload (main.upload_bim) read the whole file into memory and gave the page nothing to show; a cut
connection lost everything. Here the file comes in parts of at most PART_BYTES and is appended to a partial file
beside the session's IFCs:

    POST   /api/sessions/{id}/bim_upload/open     {filename, size, modified} -> {received, part_bytes, replaces}
    PUT    /api/sessions/{id}/bim_upload/part     ?filename&size&modified&offset   (the bytes) -> {received}
    POST   /api/sessions/{id}/bim_upload/finish   {filename, size, modified} -> {filename, ifc_files}
    DELETE /api/sessions/{id}/bim_upload          ?filename&size&modified

AN UPLOAD IS ITS FILE — name, size and date — and nothing the server must remember: the partial is
``<name>.<size>.<modified>.uploading`` (a suffix the session's ZIP leaves out and the IFC list does not match), so the
same file sent again — after a cut connection, a page reload, a backend restart, or from a second window — finds what
is there and goes on from it. A part is taken only at the offset the partial ends at; otherwise the answer is 409 with
``received`` and the page continues from there. Another version of the same name left half sent is removed when the
new one is opened. The file is checked to be a STEP IFC as soon as its head is there (a page saved as .ifc faulted the
viewer on every session load — USER 2026-10-15), and takes its place among the session's IFCs by a rename, whole."""
from __future__ import annotations

import asyncio
import glob
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.requests import ClientDisconnect

router = APIRouter(tags=["bim upload"])
_security = HTTPBearer(auto_error=False)

PART_BYTES = 8 * 1024 * 1024                                   # the largest part taken (a slow link sends smaller ones)
HEAD_BYTES = 65536                                             # where a STEP file's header is looked for
SUFFIX = ".uploading"

_ifcs_dir_of: Optional[Callable[[str], Optional[Path]]] = None   # (session_id) -> its ifcs/ folder, None: no such session
_busy: Optional[Callable[[str], Optional[str]]] = None          # (session_id) -> why its files must not change now
_on_uploaded: Optional[Callable[[Path, str], Any]] = None       # (ifcs_dir, name): what follows an IFC in place (its tiles)
_locks: Dict[str, asyncio.Lock] = {}


def configure(ifcs_dir_of: Callable[[str], Optional[Path]], busy: Optional[Callable[[str], Optional[str]]] = None,
              on_uploaded: Optional[Callable[[Path, str], Any]] = None) -> None:
    global _ifcs_dir_of, _busy, _on_uploaded
    _ifcs_dir_of, _busy, _on_uploaded = ifcs_dir_of, busy, on_uploaded


def _manager(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_security)) -> Dict[str, Any]:
    from auth import decode_token
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_token(credentials.credentials)
    if payload.get("role") not in ("admin", "manager"):
        raise HTTPException(status_code=403, detail="Admin or Manager only")
    return payload


# ── the file ───────────────────────────────────────────────────────────────────────────────────
def ifc_refusal(head: bytes, name: str) -> Optional[str]:
    """Why these first bytes are not a STEP IFC — None when they are."""
    start = head[:4096].lstrip(b"\xef\xbb\xbf \r\n\t")
    if start.startswith(b"ISO-10303-21") and b"FILE_SCHEMA" in head[:HEAD_BYTES]:
        return None
    looks = ("an HTML page (a browser 'view' page saved as .ifc — download the RAW file)"
             if start[:64].lower().lstrip().startswith((b"<!doctype", b"<html", b"<?xml"))
             else "not a STEP file (it does not start with ISO-10303-21)")
    return f"{name} is not an IFC: {looks}"


def _target(session_id: str, filename: Any, size: Any, modified: Any) -> Tuple[Path, str, int, Path]:
    """(the session's ifcs folder, the file's name, its size, its partial) — the request refused when it names no
    session, no IFC, or a session whose files must not change now."""
    if _ifcs_dir_of is None:
        raise HTTPException(status_code=503, detail="The IFC upload is not configured")
    name = str(filename or "")
    if not name or name != Path(name).name or name.startswith(".") or "\\" in name or not name.lower().endswith(".ifc"):
        raise HTTPException(status_code=400, detail="Only .ifc files are accepted (a plain file name)")
    try:
        size, modified = int(size), int(modified)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="size and modified must be whole numbers")
    if size <= 0 or modified < 0:
        raise HTTPException(status_code=400, detail=f"{name} is empty")
    ifcs = _ifcs_dir_of(session_id)
    if ifcs is None:
        raise HTTPException(status_code=404, detail="Session not found")
    why = _busy(session_id) if _busy is not None else None
    if why:
        raise HTTPException(status_code=409, detail=why)
    return Path(ifcs), name, size, Path(ifcs) / f"{name}.{size}.{modified}{SUFFIX}"


def _have(partial: Path) -> int:
    try:
        return partial.stat().st_size
    except FileNotFoundError:
        return 0


def _check_head(partial: Path, name: str, size: int) -> None:
    """Once the file's head is on disk: an IFC, or the partial is removed and the upload refused."""
    if _have(partial) < min(size, HEAD_BYTES):
        return
    with partial.open("rb") as fh:
        why = ifc_refusal(fh.read(HEAD_BYTES), name)
    if why:
        partial.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=why)


# ── the routes ─────────────────────────────────────────────────────────────────────────────────
@router.post("/api/sessions/{session_id}/bim_upload/open")
def upload_open(session_id: str, body: Dict[str, Any] = Body(...), _user: Dict[str, Any] = Depends(_manager)):
    """Where the upload of this file stands: ``received`` bytes of it are here already (0: a new upload)."""
    ifcs, name, size, partial = _target(session_id, body.get("filename"), body.get("size"), body.get("modified"))
    ifcs.mkdir(parents=True, exist_ok=True)
    for old in ifcs.glob(f"{glob.escape(name)}.*{SUFFIX}"):      # another version of this name, left half sent
        if old != partial:
            old.unlink(missing_ok=True)
            _locks.pop(str(old), None)
    received = _have(partial)
    if received > size:                                           # (cannot be this file: begun again)
        partial.unlink(missing_ok=True)
        received = 0
    return {"ok": True, "received": received, "part_bytes": PART_BYTES, "replaces": (ifcs / name).exists()}


@router.put("/api/sessions/{session_id}/bim_upload/part")
async def upload_part(session_id: str, request: Request, filename: str = Query(...), size: int = Query(...),
                      modified: int = Query(...), offset: int = Query(..., ge=0),
                      _user: Dict[str, Any] = Depends(_manager)):
    """The bytes of the file from ``offset`` on. Taken only where the partial ends: otherwise 409 with ``received``
    (the page goes on from there). What arrived before a connection was cut stays."""
    ifcs, name, size, partial = _target(session_id, filename, size, modified)
    ifcs.mkdir(parents=True, exist_ok=True)
    async with _locks.setdefault(str(partial), asyncio.Lock()):
        have = _have(partial)
        if offset != have:
            raise HTTPException(status_code=409, detail={"received": have, "why": f"{name}: {have} bytes are here, the part began at {offset}"})
        took = 0
        try:
            with partial.open("ab") as out:
                async for chunk in request.stream():
                    if took + len(chunk) > PART_BYTES or have + took + len(chunk) > size:
                        out.flush()
                        os.truncate(partial, have)               # (the part is not of this file: none of it is kept)
                        raise HTTPException(status_code=400, detail=f"{name}: the part is larger than the file ({size} bytes) or than a part ({PART_BYTES} bytes)")
                    out.write(chunk)
                    took += len(chunk)
        except ClientDisconnect:                                  # the connection was cut: what arrived stays
            return {"ok": False, "received": _have(partial)}
        except OSError as e:
            raise HTTPException(status_code=507, detail=f"{name} could not be written: {e.strerror or e}") from e
        _check_head(partial, name, size)
        return {"ok": True, "received": have + took}


@router.post("/api/sessions/{session_id}/bim_upload/finish")
async def upload_finish(session_id: str, body: Dict[str, Any] = Body(...), _user: Dict[str, Any] = Depends(_manager)):
    """The whole file is here: it takes its place among the session's IFCs (a rename), and its tiles start."""
    ifcs, name, size, partial = _target(session_id, body.get("filename"), body.get("size"), body.get("modified"))
    async with _locks.setdefault(str(partial), asyncio.Lock()):
        have = _have(partial)
        if have != size:
            if not have and (ifcs / name).is_file() and (ifcs / name).stat().st_size == size:
                pass                                              # (finished already — asked twice: the same answer)
            else:
                raise HTTPException(status_code=409, detail={"received": have, "why": f"{name}: {have} of {size} bytes are here"})
        else:
            _check_head(partial, name, size)
            os.replace(partial, ifcs / name)
            print(f"[BIM] ✅ Uploaded {name} ({size / 1e6:.1f} MB, in parts) to {session_id}", flush=True)
            if _on_uploaded is not None:
                await asyncio.to_thread(_on_uploaded, ifcs, name)
    _locks.pop(str(partial), None)
    return {"ok": True, "filename": name, "ifc_files": [f.name for f in sorted(ifcs.glob("*.ifc"))]}


@router.delete("/api/sessions/{session_id}/bim_upload")
async def upload_cancel(session_id: str, filename: str = Query(...), size: int = Query(...), modified: int = Query(...),
                        _user: Dict[str, Any] = Depends(_manager)):
    """The upload given up: what was received of it is removed."""
    _ifcs, _name, _size, partial = _target(session_id, filename, size, modified)
    async with _locks.setdefault(str(partial), asyncio.Lock()):
        partial.unlink(missing_ok=True)
    _locks.pop(str(partial), None)
    return {"ok": True}
