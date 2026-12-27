"""Beatify automix analysis server. Stdlib HTTP + numpy only.

Why stdlib: free tiers (HF Spaces CPU / Render free / Oracle Always Free)
have tight RAM; FastAPI+uvicorn+pydantic adds ~80-150MB for no benefit at
this scale. One process, threaded, SQLite cache.

Legal design: upload-only. This server never downloads from YouTube or any
streaming service. The app uploads audio it already lawfully has (downloaded
or local files), or sends a track_id for a cache lookup. Raw audio is
deleted immediately after analysis; only the small analysis JSON is cached.
"""
import hashlib, json, os, re, sqlite3, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote_plus
import analysis

PORT = int(os.environ.get("PORT", "7860"))  # HF Spaces default
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "30")) * 1024 * 1024
MAX_DURATION = float(os.environ.get("MAX_DURATION_S", "900"))
RATE = int(os.environ.get("RATE_PER_MIN", "20"))
DB = os.environ.get("CACHE_DB", "cache.db")
_lock = threading.Lock()
_hits = {}
# One analysis at a time (single-worker equivalent): concurrent ONNX
# inference multiplies activation RAM and OOMs 512 MB free tiers.
# Cache hits and /health never wait on this.
_analyze_sem = threading.Semaphore(1)

def db():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS cache(track_id TEXT, hash TEXT, json TEXT, created REAL, PRIMARY KEY(track_id, hash))")
    return c

def cache_get(track_id=None, h=None):
    with _lock:
        c = db()
        row = None
        if h:
            row = c.execute("SELECT json FROM cache WHERE hash=?", (h,)).fetchone()
        if not row and track_id:
            row = c.execute("SELECT json FROM cache WHERE track_id=? ORDER BY created DESC", (track_id,)).fetchone()
        c.close()
    if not row:
        return None
    obj = json.loads(row[0])
    # pre-contract cache entries lack version:1 and the client would
    # reject them forever; treat as a miss so they get re-analyzed
    return obj if obj.get("version") == 1 else None

def cache_put(track_id, h, obj):
    with _lock:
        c = db()
        c.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?,?)",
                  (track_id or "", h or "", json.dumps(obj), time.time()))
        c.commit(); c.close()

def rate_ok(ip):
    now = time.time()
    with _lock:
        lst = [t for t in _hits.get(ip, []) if now - t < 60]
        lst.append(now); _hits[ip] = lst
    return len(lst) <= RATE

def parse_multipart(body, content_type):
    """Minimal multipart/form-data parser: returns (fields, files)."""
    m = re.search(r"boundary=(.+)", content_type)
    if not m:
        return {}, {}
    boundary = m.group(1).strip().strip('"').encode()
    fields, files = {}, {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]  # exactly the delimiter CRLF, never audio bytes
        name = re.search(rb'name="([^"]+)"', head)
        if not name:
            continue
        name = name.group(1).decode()
        fn = re.search(rb'filename="([^"]*)"', head)
        if fn and fn.group(1):
            files[name] = (fn.group(1).decode(), data)
        else:
            fields[name] = data.decode(errors="replace")
    return fields, files

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = urlparse(self.path)
        if p.path in ("/health", "/healthz", "/"):
            model = os.path.exists(analysis.model_path())
            return self.send_json(200, {"ok": True, "schema": analysis.SCHEMA,
                                        "beat_this_model": model,
                                        "model_variant": analysis.model_variant(),
                                        "cost": "free"})
        m = re.match(r"/analysis/(.+)", p.path)
        if m:
            tid = unquote_plus(m.group(1))
            hit = cache_get(track_id=tid)
            if hit:
                hit["cached"] = True
                hit["track_id"] = tid  # client requires exact echo
                return self.send_json(200, hit)
            return self.send_json(404, {"error": "not_cached",
                "hint": "POST /analyze with audio upload, then it is cached by track_id"})
        return self.send_json(404, {"error": "not_found"})
    def do_POST(self):
        p = urlparse(self.path)
        if p.path == "/clash":
            if not rate_ok(self.client_address[0]):
                return self.send_json(429, {"error": "rate_limited"})
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > 65536:
                return self.send_json(413, {"error": "bad_body"})
            try:
                req = json.loads(self.rfile.read(length))
                a = cache_get(track_id=req["track_a"]); b = cache_get(track_id=req["track_b"])
                if not a or not b:
                    return self.send_json(404, {"error": "not_cached",
                        "hint": "analyze both tracks first"})
                a["track_id"], b["track_id"] = req["track_a"], req["track_b"]
                return self.send_json(200, analysis.clash_analyses(
                    a, b, float(req.get("crossfade_s", 16))))
            except Exception as e:
                return self.send_json(400, {"error": "bad_clash_request", "detail": str(e)})
        if p.path != "/analyze":
            return self.send_json(404, {"error": "not_found"})
        if not rate_ok(self.client_address[0]):
            return self.send_json(429, {"error": "rate_limited"})
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_UPLOAD:
            return self.send_json(413, {"error": "upload_too_large_or_empty",
                                        "max_mb": MAX_UPLOAD // 1048576})
        body = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        track_id, audio = None, None
        if "multipart" in ctype:
            fields, files = parse_multipart(body, ctype)
            track_id = fields.get("track_id")
            if files:
                # client contract: file field is exactly "audio"
                audio = (files.get("audio") or next(iter(files.values())))[1]
        else:  # raw audio body, ?track_id=
            track_id = parse_qs(p.query).get("track_id", [None])[0]
            audio = body
        if not audio:
            return self.send_json(400, {"error": "no_audio"})
        h = hashlib.sha256(audio).hexdigest()
        hit = cache_get(track_id, h)
        if hit:
            hit["cached"] = True
            if track_id:
                # hash hit may carry another id; client requires echo
                hit["track_id"] = track_id
            return self.send_json(200, hit)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
                f.write(audio); tmp = f.name
            with _analyze_sem:
                x = analysis.decode(tmp)
                if len(x) / analysis.SR > MAX_DURATION:
                    return self.send_json(413, {"error": "too_long", "max_s": MAX_DURATION})
                result = analysis.analyze_pcm(x, track_id)
            result["audio_sha256"] = h
            result["cached"] = False
            cache_put(track_id, h, result)
            return self.send_json(200, result)
        except ValueError as e:
            return self.send_json(422, {"error": "undecodable_audio", "detail": str(e)})
        finally:
            if tmp and os.path.exists(tmp):
                os.unlink(tmp)  # raw audio never stored

if __name__ == "__main__":
    print(f"automix-server on :{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
