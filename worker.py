#!/usr/bin/env python3
"""Bird ID inference worker — runs on the Windows PC (FREEHPGAMER).

The NUC serves the page; this worker does the identifying because the PC
has the RAM. Models are downloaded separately (see README) and are NOT
committed to git:
  - BirdNET+ V3.0 acoustic (ONNX FP16) via the official `birdnet` package
  - WingCLIP-0.3 int8 ONNX + text classifier in ./models

Binds to the Tailscale IP only and requires a shared token header.
"""
import csv
import io
import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
HOST = os.environ.get("BIRD_WORKER_HOST", "100.64.20.50")
PORT = int(os.environ.get("BIRD_WORKER_PORT", "8489"))


def load_token():
    if os.environ.get("BIRD_WORKER_TOKEN"):
        return os.environ["BIRD_WORKER_TOKEN"]
    try:
        return json.loads((ROOT / "config.json").read_text()).get("worker_token", "")
    except Exception:
        return ""


TOKEN = load_token()
LOCK = threading.Lock()
_state = {"sound": None, "geo": None, "photo": None, "photo_labels": None, "photo_classifier": None}


# ---------- photo: WingCLIP-0.3 ----------
def load_photo():
    if _state["photo"] is not None:
        return
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(MODELS / "wingclip_visual_int8.onnx"), providers=["CPUExecutionProvider"]
    )
    classifier = np.load(MODELS / "text_classifier_fp32.npy").astype("float32")
    classifier /= np.linalg.norm(classifier, axis=1, keepdims=True) + 1e-9
    labels = json.loads((MODELS / "wingclip_labels.json").read_text())
    _state.update(photo=sess, photo_classifier=classifier, photo_labels=labels)


def identify_photo(data):
    import numpy as np
    from PIL import Image, ImageOps

    load_photo()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    # CLIP preprocessing: resize shorter side to 224/0.9, center-crop 224.
    target = round(224 / 0.9)
    w, h = img.size
    scale = target / min(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    left = (img.width - 224) // 2
    top = (img.height - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = np.asarray(img).astype("float32") / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype="float32")
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype="float32")
    arr = ((arr - mean) / std).transpose(2, 0, 1)[None]
    sess = _state["photo"]
    emb = sess.run(None, {sess.get_inputs()[0].name: arr})[0][0].astype("float32")
    emb /= np.linalg.norm(emb) + 1e-9
    sims = _state["photo_classifier"] @ emb
    top_idx = np.argsort(sims)[-10:][::-1]
    # Softmax over the top candidates with a CLIP-like temperature so the
    # percentages read as relative match strength, not fake certainty.
    vals = sims[top_idx]
    probs = np.exp((vals - vals.max()) / 0.01)
    probs = probs / probs.sum()
    results = []
    for i, p in zip(top_idx, probs):
        common, scientific, *_ = _state["photo_labels"][int(i)]
        results.append({
            "common_name": common,
            "scientific_name": scientific,
            "confidence": round(float(p), 4),
            "similarity": round(float(sims[i]), 4),
        })
    return {"model": "WingCLIP-0.3 (11,167 species)", "results": results,
            "note": "Percentages are relative match strength among the top candidates."}


# ---------- sound: BirdNET+ V3.0 ----------
def load_sound():
    if _state["sound"] is None:
        import birdnet
        _state["sound"] = birdnet.load("acoustic", "3.0", "onnx", precision="fp16")
    return _state["sound"]


def load_geo():
    if _state["geo"] is None:
        import birdnet
        _state["geo"] = birdnet.load("geo", "3.0", "onnx", precision="fp16")
    return _state["geo"]


def rows_from_result(result):
    """Normalize birdnet result objects across versions into dict rows."""
    for attr in ("to_dataframe", "to_pandas"):
        fn = getattr(result, attr, None)
        if callable(fn):
            try:
                df = fn()
                return df.to_dict("records")
            except Exception:
                pass
    if hasattr(result, "to_csv"):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = f.name
        try:
            result.to_csv(path)
            with open(path, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        finally:
            os.unlink(path)
    if isinstance(result, (list, tuple)):
        return [dict(r) if not isinstance(r, dict) else r for r in result]
    raise RuntimeError(f"Unrecognized birdnet result type: {type(result)}")


def split_species(name):
    name = str(name or "")
    if "_" in name:
        sci, common = name.split("_", 1)
        return common.strip(), sci.strip()
    return name, ""


def fmt_time(v):
    try:
        s = float(v)
        return f"{int(s // 60)}:{int(s % 60):02d}"
    except Exception:
        return str(v or "")


def identify_audio(data, lat=None, lon=None):
    model = load_sound()
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "input.bin"
        wav = Path(td) / "input.wav"
        src.write_bytes(data)
        # Decode anything the browser/phone sends (webm/opus, m4a, mp3...)
        # to 32 kHz mono WAV, which is what BirdNET V3 expects.
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-ac", "1", "-ar", "32000", "-t", "300", str(wav)],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0 or not wav.exists():
            raise ValueError("Could not decode that audio file. Try WAV, MP3, M4A, or a fresh recording.")
        result = model.predict(str(wav))
    rows = rows_from_result(result)

    geo_scores = {}
    geo_note = ""
    if lat is not None and lon is not None:
        try:
            week = min(48, max(1, int(time.strftime("%U")) + 1))
            geo_rows = rows_from_result(load_geo().predict(float(lat), float(lon), week=week))
            for r in geo_rows:
                common, sci = split_species(r.get("species_name") or r.get("species") or "")
                geo_scores[(common.lower(), sci.lower())] = float(r.get("confidence") or 0)
            geo_note = "Ranked with location + season likelihood."
        except Exception as e:
            geo_note = f"Location ranking unavailable ({e}); raw sound scores shown."

    best = {}
    for r in rows:
        common, sci = split_species(r.get("species_name") or r.get("species") or "")
        if not common:
            continue
        conf = float(r.get("confidence") or 0)
        if conf < 0.05:
            continue
        geo = geo_scores.get((common.lower(), sci.lower()))
        # Gentle rerank: a species that never occurs here in this season
        # needs a much stronger call to stay on top, but is never hidden.
        adjusted = conf * (0.3 + 0.7 * geo) if geo is not None else conf
        key = (common.lower(), sci.lower())
        entry = {
            "common_name": common,
            "scientific_name": sci,
            "confidence": round(conf, 4),
            "_adjusted": adjusted,
            "when": fmt_time(r.get("start_time")),
            "geo_note": (f"Location/season likelihood {round(geo * 100)}%" if geo is not None else ""),
        }
        if key not in best or adjusted > best[key]["_adjusted"]:
            best[key] = entry
    results = sorted(best.values(), key=lambda x: -x["_adjusted"])[:10]
    for r in results:
        r.pop("_adjusted", None)
    return {"model": "BirdNET+ V3.0 (11,725 classes)", "results": results, "note": geo_note}


class Handler(BaseHTTPRequestHandler):
    server_version = "BirdWorker/1.0"

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        return not TOKEN or self.headers.get("X-Bird-Token") == TOKEN

    def do_GET(self):
        if urlparse(self.path).path == "/health":
            self.send_json({
                "ok": True,
                "worker_host": "FREEHPGAMER",
                "sound_model": "BirdNET+ V3.0" + (" (loaded)" if _state["sound"] else ""),
                "photo_model": "WingCLIP-0.3" + (" (loaded)" if _state["photo"] else ""),
            })
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if not self.authorized():
            return self.send_json({"error": "bad token"}, 403)
        n = int(self.headers.get("Content-Length") or 0)
        if n > 60 * 1024 * 1024:
            return self.send_json({"error": "File too large (60 MB max)."}, 413)
        data = self.rfile.read(n) if n else b""
        qs = parse_qs(u.query)
        try:
            with LOCK:
                if u.path == "/identify/photo":
                    self.send_json(identify_photo(data))
                elif u.path == "/identify/audio":
                    lat = qs.get("lat", [None])[0]
                    lon = qs.get("lon", [None])[0]
                    self.send_json(identify_audio(data, lat, lon))
                else:
                    self.send_json({"error": "not found"}, 404)
        except Exception as e:
            print("ERROR", u.path, repr(e), flush=True)
            self.send_json({"error": str(e)}, 500)


if __name__ == "__main__":
    print(f"Bird ID worker on {HOST}:{PORT} (models in {MODELS})", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
