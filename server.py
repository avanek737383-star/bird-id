#!/usr/bin/env python3
"""Bird ID front door on the NUC.

Serves the page and life list, and forwards identification work to the
Windows PC worker (FREEHPGAMER), which has the RAM for the models.
Tailnet-only via Tailscale Serve; never Funnel this.
"""
import csv
import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", "8129"))
WORKER = os.environ.get("BIRD_WORKER_URL", "http://100.64.20.50:8489").rstrip("/")
CONFIG = ROOT / "config.json"
DATA = ROOT / "data"
LIFE = DATA / "life-list.json"
MAX_BYTES = 60 * 1024 * 1024


def token():
    if os.environ.get("BIRD_WORKER_TOKEN"):
        return os.environ["BIRD_WORKER_TOKEN"]
    try:
        return json.loads(CONFIG.read_text()).get("worker_token", "")
    except Exception:
        return ""


def worker_request(path, body=None, headers=None, timeout=240):
    req = urllib.request.Request(WORKER + path, data=body, method="POST" if body is not None else "GET")
    if token():
        req.add_header("X-Bird-Token", token())
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def load_life():
    try:
        return json.loads(LIFE.read_text())
    except Exception:
        return []


def save_life(items):
    DATA.mkdir(exist_ok=True)
    tmp = LIFE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2))
    tmp.replace(LIFE)


class Handler(BaseHTTPRequestHandler):
    server_version = "BirdID/1.0"

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BYTES:
            raise ValueError("File too large (60 MB max).")
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            body = (ROOT / "public" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/health":
            try:
                h = worker_request("/health", timeout=5)
                h["worker_ok"] = True
                self.send_json(h)
            except Exception as e:
                self.send_json({"worker_ok": False, "error": str(e)})
        elif u.path == "/api/life-list":
            self.send_json(load_life())
        elif u.path == "/api/life-list.csv":
            out = io.StringIO()
            w = csv.writer(out)
            w.writerow(["common_name", "scientific_name", "kind", "confidence", "saved_at"])
            for x in load_life():
                w.writerow([x.get(k, "") for k in ("common_name", "scientific_name", "kind", "confidence", "saved_at")])
            body = out.getvalue().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Disposition", "attachment; filename=bird-life-list.csv")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/api/identify/audio", "/api/identify/photo"):
                kind = u.path.rsplit("/", 1)[1]
                body = self.read_body()
                if not body:
                    return self.send_json({"error": "Empty upload."}, 400)
                qs = parse_qs(u.query)
                path = f"/identify/{kind}"
                params = []
                for k in ("lat", "lon"):
                    if k in qs:
                        params.append(f"{k}={qs[k][0]}")
                if params:
                    path += "?" + "&".join(params)
                result = worker_request(path, body=body, headers={
                    "Content-Type": self.headers.get("Content-Type", "application/octet-stream"),
                    "X-Filename": self.headers.get("X-Filename", kind),
                })
                self.send_json(result)
            elif u.path == "/api/life-list":
                item = json.loads(self.read_body() or b"{}")
                if not item.get("common_name"):
                    return self.send_json({"error": "common_name required"}, 400)
                items = load_life()
                entry = {
                    "id": uuid.uuid4().hex[:12],
                    "common_name": str(item["common_name"])[:120],
                    "scientific_name": str(item.get("scientific_name", ""))[:120],
                    "kind": str(item.get("kind", ""))[:20],
                    "confidence": float(item.get("confidence") or 0),
                    "saved_at": time.strftime("%Y-%m-%d %H:%M"),
                }
                items.insert(0, entry)
                save_life(items)
                self.send_json(entry, 201)
            else:
                self.send_json({"error": "not found"}, 404)
        except urllib.error.URLError as e:
            self.send_json({"error": f"Windows worker unreachable — is FREEHPGAMER awake? ({e})"}, 502)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_DELETE(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/life-list/"):
            ident = u.path.rsplit("/", 1)[1]
            save_life([x for x in load_life() if x.get("id") != ident])
            self.send_json({"ok": True})
        else:
            self.send_json({"error": "not found"}, 404)


if __name__ == "__main__":
    print(f"Bird ID on 127.0.0.1:{PORT}, worker {WORKER}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
