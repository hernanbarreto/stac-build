"""An IFC uploaded in parts (USER 2026-12-14: "deberia indicar si sube si no sube, si hay error, por que porcentaje
va" / "lo quiero subir yo, y que me indique correctamente el sistema"): resumed where it was cut, never half in place."""
import os

import pytest

IFC = (b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');\n"
       b"FILE_NAME('a.ifc','2026-12-14T00:00:00',(''),(''),'','','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n")


@pytest.fixture()
def client(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import bim_upload_api as R
    ifcs = tmp_path / "projects" / "site_a" / "ifcs"
    ifcs.parent.mkdir(parents=True)
    busy, made = {}, []
    R.configure(lambda sid: ifcs if sid == "site_a" else None, busy=lambda sid: busy.get(sid),
                on_uploaded=lambda d, n: made.append((d, n)))
    R._locks.clear()
    app = FastAPI()
    app.include_router(R.router)
    app.dependency_overrides[R._manager] = lambda: {"username": "tester", "role": "admin"}
    return TestClient(app), ifcs, busy, made, R


def _file(n: int) -> bytes:
    return IFC + os.urandom(n - len(IFC) - 8) + b"ENDSEC;\n"


def test_a_file_goes_up_in_parts_and_takes_its_place_whole(client):
    c, ifcs, busy, made, R = client
    data, who = _file(300_000), dict(filename="model.ifc", size=300_000, modified=1_700_000_000_000)
    o = c.post("/api/sessions/site_a/bim_upload/open", json=who).json()
    assert o == {"ok": True, "received": 0, "part_bytes": R.PART_BYTES, "replaces": False}
    off = 0
    for part in (100_000, 120_000, 80_000):
        r = c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": off}, content=data[off:off + part])
        assert r.status_code == 200 and r.json() == {"ok": True, "received": off + part}
        off += part
        assert not (ifcs / "model.ifc").exists()                       # never half in place
        assert [p.name for p in ifcs.iterdir()] == ["model.ifc.300000.1700000000000.uploading"]
    f = c.post("/api/sessions/site_a/bim_upload/finish", json=who)
    assert f.status_code == 200 and f.json() == {"ok": True, "filename": "model.ifc", "ifc_files": ["model.ifc"]}
    assert (ifcs / "model.ifc").read_bytes() == data and [p.name for p in ifcs.iterdir()] == ["model.ifc"]
    assert made == [(ifcs, "model.ifc")]                                # what follows an IFC in place: once
    assert c.post("/api/sessions/site_a/bim_upload/finish", json=who).status_code == 200 and len(made) == 1   # asked twice
    # the same name uploaded again: it says it replaces, and does so only when whole
    data2, who2 = _file(200_000), dict(filename="model.ifc", size=200_000, modified=1_800_000_000_000)
    assert c.post("/api/sessions/site_a/bim_upload/open", json=who2).json()["replaces"] is True
    c.put("/api/sessions/site_a/bim_upload/part", params={**who2, "offset": 0}, content=data2[:150_000])
    assert (ifcs / "model.ifc").read_bytes() == data
    c.put("/api/sessions/site_a/bim_upload/part", params={**who2, "offset": 150_000}, content=data2[150_000:])
    assert c.post("/api/sessions/site_a/bim_upload/finish", json=who2).status_code == 200
    assert (ifcs / "model.ifc").read_bytes() == data2


def test_an_upload_that_was_cut_goes_on_from_what_is_there(client):
    c, ifcs, busy, made, R = client
    data, who = _file(250_000), dict(filename="big.ifc", size=250_000, modified=42)
    c.post("/api/sessions/site_a/bim_upload/open", json=who)
    c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": 0}, content=data[:90_000])
    # the page was reloaded (or the backend restarted, or a second window sends the same file): where does it stand?
    R._locks.clear()
    assert c.post("/api/sessions/site_a/bim_upload/open", json=who).json()["received"] == 90_000
    # a part that does not begin where the file ends is not taken, and the answer says where it ends
    r = c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": 0}, content=data[:50_000])
    assert r.status_code == 409 and r.json()["detail"]["received"] == 90_000
    r = c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": 120_000}, content=data[120_000:])
    assert r.status_code == 409 and r.json()["detail"]["received"] == 90_000
    assert c.post("/api/sessions/site_a/bim_upload/finish", json=who).status_code == 409      # not whole: not placed
    c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": 90_000}, content=data[90_000:])
    assert c.post("/api/sessions/site_a/bim_upload/finish", json=who).status_code == 200
    assert (ifcs / "big.ifc").read_bytes() == data
    # ANOTHER version of the name left half sent is removed when the new one is opened
    c.put("/api/sessions/site_a/bim_upload/part", params={"filename": "big.ifc", "size": 999_999, "modified": 7, "offset": 0}, content=data[:70_000])
    assert (ifcs / "big.ifc.999999.7.uploading").exists()
    c.post("/api/sessions/site_a/bim_upload/open", json=dict(filename="big.ifc", size=250_000, modified=43))
    assert not (ifcs / "big.ifc.999999.7.uploading").exists()


def test_what_is_refused_and_a_cancelled_upload(client):
    c, ifcs, busy, made, R = client
    who = dict(filename="page.ifc", size=100_000, modified=1)
    # not an IFC: said as soon as its head is here, and nothing of it is kept
    r = c.put("/api/sessions/site_a/bim_upload/part", params={**who, "offset": 0}, content=b"<!DOCTYPE html><html>" + b"x" * 99_979)
    assert r.status_code == 400 and "is not an IFC" in r.json()["detail"] and "HTML page" in r.json()["detail"]
    assert not list(ifcs.iterdir()) and not made
    # more bytes than the file has: none of that part is kept
    good = dict(filename="ok.ifc", size=100_000, modified=1)
    data = _file(100_000)
    c.put("/api/sessions/site_a/bim_upload/part", params={**good, "offset": 0}, content=data[:60_000])
    r = c.put("/api/sessions/site_a/bim_upload/part", params={**good, "offset": 60_000}, content=data[60_000:] + b"more")
    assert r.status_code == 400 and (ifcs / "ok.ifc.100000.1.uploading").stat().st_size == 60_000
    # names, sessions, a session being downloaded
    for bad in ("../x.ifc", "x.txt", ".hidden.ifc", "a/b.ifc", ""):
        assert c.post("/api/sessions/site_a/bim_upload/open", json=dict(filename=bad, size=10, modified=1)).status_code == 400, bad
    assert c.post("/api/sessions/site_a/bim_upload/open", json=dict(filename="x.ifc", size=0, modified=1)).status_code == 400
    assert c.post("/api/sessions/nope/bim_upload/open", json=good).status_code == 404
    busy["site_a"] = "the session site_a is being downloaded as a ZIP: wait for it to end"
    r = c.put("/api/sessions/site_a/bim_upload/part", params={**good, "offset": 60_000}, content=data[60_000:])
    assert r.status_code == 409 and "being downloaded" in r.json()["detail"]
    busy.clear()
    # cancelled: what was received is removed
    assert c.delete("/api/sessions/site_a/bim_upload", params=good).status_code == 200
    assert not list(ifcs.iterdir())
    assert c.post("/api/sessions/site_a/bim_upload/open", json=good).json()["received"] == 0


def test_only_a_manager_uploads(client):
    c, ifcs, busy, made, R = client
    c.app.dependency_overrides.clear()
    assert c.post("/api/sessions/site_a/bim_upload/open", json=dict(filename="x.ifc", size=10, modified=1)).status_code == 401


def test_the_session_zip_leaves_a_partial_out(tmp_path):
    import session_archive as A
    assert "x.ifc.10.1.uploading".endswith(A.SKIP_SUFFIXES)
