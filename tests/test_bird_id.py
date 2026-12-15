import json
import sys
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server
import worker


def test_split_species():
    assert worker.split_species("Poecile atricapillus_Black-capped Chickadee") == (
        "Black-capped Chickadee", "Poecile atricapillus")
    assert worker.split_species("Mystery") == ("Mystery", "")


def test_fmt_time():
    assert worker.fmt_time(0) == "0:00"
    assert worker.fmt_time(65) == "1:05"
    assert worker.fmt_time("bad") == "bad"


def test_page_has_tabs_and_attribution():
    html = (Path(__file__).parent.parent / "public" / "index.html").read_text()
    for needle in ("tab-sound", "tab-photo", "tab-life", "BirdNET", "WingCLIP", "CC BY-NC"):
        assert needle in html
    # Tabs stay centered on one line (Andrew, Dec 15, 2026 phone check).
    assert "flex-wrap:nowrap;justify-content:center" in html
    assert ".tabs button{flex:1 1 0" in html


def test_life_list_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path)
    monkeypatch.setattr(server, "LIFE", tmp_path / "life-list.json")
    server.save_life([{"id": "x", "common_name": "Blue Jay"}])
    assert server.load_life()[0]["common_name"] == "Blue Jay"


def test_server_health_without_worker(monkeypatch):
    monkeypatch.setattr(server, "WORKER", "http://127.0.0.1:9")
    srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/api/health", timeout=5) as r:
            data = json.loads(r.read())
        assert data["worker_ok"] is False
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/", timeout=5) as r:
            assert b"Bird ID" in r.read()
    finally:
        srv.shutdown()
