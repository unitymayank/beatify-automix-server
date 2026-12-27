"""Beatify automix analysis server. Stdlib HTTP + numpy only.

Why stdlib: free tiers (HF Spaces CPU / Render free / Oracle Always Free)
have tight RAM; FastAPI+uvicorn+pydantic adds ~80-150MB for no benefit at
this scale. One process, threaded, SQLite cache.

Legal design: upload-only. This server never downloads from YouTube or any
streaming service. The app uploads audio it already lawfully has (downloaded
or local files), or sends a track_id for a cache lookup. Raw audio is
deleted immediately after analysis; only the small analysis JSON is cached.

Cache trust model: an upload is trusted only by its audio SHA-256. A
track_id supplied with an upload never returns another recording's cached
analysis; on a hash miss the upload is analyzed and (re)bound to that
track_id. GET /analysis/<track_id> is the only track_id lookup.
"""
import hashlib, json, math, os, re, sqlite3, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote_plus
# analysis (numpy) imported lazily AFTER bind: on Render free 0.1 CPU
# numpy import can take tens of seconds; health must answer before it.
_analysis=None
_analysis_lock=threading.Lock()
def analysis_module():
    global _analysis
    if _analysis is None:
        with _analysis_lock:
            if _analysis is None:
                import analysis as _a
                _analysis=_a
    return _analysis

def _env_int(name, default, lo, hi):
    try:
        return max(lo, min(hi, int(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default

def _env_float(name, default, lo, hi):
    try:
        v = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v)) if math.isfinite(v) else default

PORT = _env_int("PORT", 7860, 1, 65535)  # HF Spaces default
MAX_UPLOAD = _env_int("MAX_UPLOAD_MB", 30, 1, 200) * 1024 * 1024
MAX_DURATION = _env_float("MAX_DURATION_S", 600, 5, 3600)
RATE = _env_int("RATE_PER_MIN", 20, 1, 100000)
DB = os.environ.get("CACHE_DB", "cache.db")
CACHE_MAX_ROWS = _env_int("CACHE_MAX_ROWS", 5000, 1, 1000000)
ANALYZE_WAIT_S = _env_float("ANALYZE_WAIT_S", 10, 0, 300)
ANALYSIS_DEADLINE_S = _env_float("ANALYSIS_DEADLINE_S", 90, 1, 3600)
SOCKET_TIMEOUT_S = _env_float("SOCKET_TIMEOUT_S", 30, 1, 600)
MIN_DURATION_S = 5.0
RMS_FLOOR = 1e-4  # below ~-80 dBFS RMS is silence, not a track
_lock = threading.Lock()
_hits = {}
_hits_swept = 0.0
# One analysis at a time (single-worker equivalent): concurrent ONNX
# inference multiplies activation RAM and OOMs 512 MB free tiers.
# Cache hits and /health never wait on this. Waiting is bounded: a
# queued request gets 503 + Retry-After instead of hanging to the
# client's timeout.
_analyze_sem = threading.Semaphore(1)
# At most 2 upload connections hold a body in RAM at once. Acquired
# before the body is read, so a slow/oversized upload flood cannot
# pin unbounded handler threads + buffers.
_upload_sem = threading.Semaphore(2)

def sanitize(obj):
    """Recursively replace non-finite floats (NaN/Infinity, which are
    not valid JSON and poison the cache/client) with 0.0, and unwrap
    numpy-style scalars via .item()."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return sanitize(item())
        except Exception:
            return str(obj)
    return obj

def db():
    c = sqlite3.connect(DB, timeout=5)
    try:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=5000")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("CREATE TABLE IF NOT EXISTS cache(track_id TEXT, hash TEXT, "
                  "json TEXT, created REAL, variant TEXT, revision TEXT, "
                  "PRIMARY KEY(track_id, hash))")
        cols = {r[1] for r in c.execute("PRAGMA table_info(cache)")}
        for col in ("variant", "revision"):  # migrate pre-existing DBs
            if col not in cols:
                c.execute(f"ALTER TABLE cache ADD COLUMN {col} TEXT")
        return c
    except Exception:
        c.close()
        raise

def _expected_variant_revision():
    return analysis_module().cache_variant(), analysis_module().ANALYSIS_REVISION

def cache_get(track_id=None, h=None):
    """Hash lookup when h is given (upload path: track_id is ignored,
    never a fallback); track_id lookup only when h is absent (GET).
    Cache is disposable: DB errors are a miss, never a 500."""
    variant, revision = _expected_variant_revision()
    try:
        with _lock:
            c = db()
            try:
                if h:
                    rows = c.execute(
                        "SELECT rowid, json, variant, revision FROM cache "
                        "WHERE hash=? ORDER BY created DESC, rowid DESC",
                        (h,)).fetchall()
                elif track_id:
                    rows = c.execute(
                        "SELECT rowid, json, variant, revision FROM cache "
                        "WHERE track_id=? ORDER BY created DESC, rowid DESC",
                        (track_id,)).fetchall()
                else:
                    return None
                obj = None
                for rowid, payload, row_variant, row_revision in rows:
                    try:
                        candidate = json.loads(payload)
                    except (TypeError, ValueError):
                        candidate = None
                    # Variant/revision mismatch (incl. legacy NULL rows
                    # and pre-contract entries without version:1) is a
                    # miss; drop the stale row so it cannot shadow a
                    # matching older row or a re-put.
                    if (row_variant != variant or row_revision != revision
                            or not isinstance(candidate, dict)
                            or candidate.get("version") != 1):
                        c.execute("DELETE FROM cache WHERE rowid=?", (rowid,))
                        continue
                    obj = candidate
                    # LRU touch.
                    c.execute("UPDATE cache SET created=? WHERE rowid=?",
                              (time.time(), rowid))
                    break
                c.commit()
            finally:
                c.close()
    except sqlite3.Error:
        return None
    return sanitize(obj) if obj is not None else None

def cache_put(track_id, h, obj):
    clean = sanitize(obj)
    payload = json.dumps(clean, allow_nan=False)
    variant, revision = _expected_variant_revision()
    try:
        with _lock:
            c = db()
            try:
                c.execute(
                    "INSERT OR REPLACE INTO cache"
                    "(track_id, hash, json, created, variant, revision) "
                    "VALUES(?,?,?,?,?,?)",
                    (track_id or "", h or "", payload, time.time(),
                     variant, revision))
                # LRU cap: keep the CACHE_MAX_ROWS most recently used.
                c.execute(
                    "DELETE FROM cache WHERE rowid NOT IN "
                    "(SELECT rowid FROM cache "
                    "ORDER BY created DESC, rowid DESC LIMIT ?)",
                    (max(1, int(CACHE_MAX_ROWS)),))
                c.commit()
            finally:
                c.close()
    except sqlite3.Error:
        pass  # disposable cache: a failed put must not fail analysis

def rate_ok(ip):
    """Fixed 60 s window. Rejected requests are not counted (they must
    not extend their own ban), and stale IPs are evicted."""
    global _hits_swept
    now = time.time()
    with _lock:
        if now - _hits_swept >= 60 or len(_hits) > 1024:
            _hits_swept = now
            for key in list(_hits):
                lst = [t for t in _hits[key] if now - t < 60]
                if lst:
                    _hits[key] = lst
                else:
                    del _hits[key]
        lst = [t for t in _hits.get(ip, []) if now - t < 60]
        if len(lst) >= RATE:
            _hits[ip] = lst
            return False
        lst.append(now)
        _hits[ip] = lst
    return True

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
    # Slow-loris guard: any single socket read/write stalls at most
    # this long. (Processing time between read and write is not a
    # socket operation, so a long analysis does not trip it.)
    timeout = SOCKET_TIMEOUT_S

    def setup(self):
        super().setup()
        try:
            self.connection.settimeout(SOCKET_TIMEOUT_S)
        except OSError:
            pass

    def log_message(self, *a):
        pass

    def send_json(self, code, obj, headers=None):
        body = json.dumps(sanitize(obj), allow_nan=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass

    def _rate_limited(self):
        return self.send_json(429, {"error": "rate_limited"},
                              {"Retry-After": 60})

    def _content_length(self):
        """int length, or None after sending 400 for a missing /
        non-numeric / negative Content-Length."""
        raw = self.headers.get("Content-Length")
        if raw is None:
            self.send_json(400, {"error": "bad_content_length"})
            return None
        try:
            length = int(raw.strip(), 10)
        except (ValueError, AttributeError):
            self.send_json(400, {"error": "bad_content_length"})
            return None
        if length < 0:
            self.send_json(400, {"error": "bad_content_length"})
            return None
        return length

    def do_GET(self):
        p = urlparse(self.path)
        if p.path in ("/health", "/healthz", "/"):
            # Health is exempt from rate limiting (platform probes)
            # and reports the variant actually present on disk.
            if _analysis is None:
                # Still importing numpy: report liveness only, do not
                # block the platform health probe on the import.
                return self.send_json(200, {"ok": True,
                    "schema": "beatify-automix/1", "starting": True,
                    "beat_this_model": False, "model_variant": None,
                    "cost": "free"})
            actual = _analysis.actual_model_variant()
            return self.send_json(200, {"ok": True, "schema": _analysis.SCHEMA,
                                        "beat_this_model": actual is not None,
                                        "model_variant": actual,
                                        "configured_model_variant":
                                            _analysis.model_variant(),
                                        "cost": "free"})
        if not rate_ok(self.client_address[0]):
            return self._rate_limited()
        m = re.match(r"/analysis/(.+)", p.path)
        if m:
            tid = unquote_plus(m.group(1))
            if len(tid) > 512:
                return self.send_json(400, {"error": "bad_track_id"})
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
            return self._clash()
        if p.path != "/analyze":
            if not rate_ok(self.client_address[0]):
                return self._rate_limited()
            return self.send_json(404, {"error": "not_found"})
        return self._analyze(p)

    def _clash(self):
        length = self._content_length()
        if length is None:
            return
        if length <= 0 or length > 65536:
            return self.send_json(413, {"error": "bad_body"})
        if not rate_ok(self.client_address[0]):
            return self._rate_limited()
        try:
            body = self.rfile.read(length)
        except (TimeoutError, OSError):
            return self.send_json(400, {"error": "bad_clash_request"})
        if len(body) != length:
            return self.send_json(400, {"error": "bad_clash_request"})
        # Validate types/ranges before touching the cache; never leak
        # exception text to the client.
        try:
            req = json.loads(body)
        except ValueError:
            return self.send_json(400, {"error": "bad_clash_request"})
        if not isinstance(req, dict):
            return self.send_json(400, {"error": "bad_clash_request"})
        track_a, track_b = req.get("track_a"), req.get("track_b")
        crossfade = req.get("crossfade_s", 16)
        if (not isinstance(track_a, str) or not 1 <= len(track_a) <= 512
                or not isinstance(track_b, str) or not 1 <= len(track_b) <= 512
                or isinstance(crossfade, bool)
                or not isinstance(crossfade, (int, float))
                or not math.isfinite(crossfade)
                or not 1 <= crossfade <= 60):
            return self.send_json(400, {"error": "bad_clash_request"})
        a = cache_get(track_id=track_a)
        b = cache_get(track_id=track_b)
        if not a or not b:
            return self.send_json(404, {"error": "not_cached",
                "hint": "analyze both tracks first"})
        a["track_id"], b["track_id"] = track_a, track_b
        try:
            result = analysis_module().clash_analyses(a, b, float(crossfade))
        except ValueError:
            return self.send_json(400, {"error": "bad_clash_request"})
        except Exception:
            return self.send_json(500, {"error": "clash_failed"})
        return self.send_json(200, result)

    def _analyze(self, p):
        length = self._content_length()
        if length is None:
            return
        if length <= 0 or length > MAX_UPLOAD:
            return self.send_json(413, {"error": "upload_too_large_or_empty",
                                        "max_mb": MAX_UPLOAD // 1048576})
        # Connection semaphore BEFORE reading the body (max 2 uploads).
        if not _upload_sem.acquire(blocking=False):
            return self.send_json(503, {"error": "server_busy"},
                                  {"Retry-After": 5})
        try:
            if not rate_ok(self.client_address[0]):
                return self._rate_limited()
            try:
                body = self.rfile.read(length)
            except (TimeoutError, OSError):
                return self.send_json(400, {"error": "incomplete_upload"})
            if len(body) != length:
                return self.send_json(400, {"error": "incomplete_upload"})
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
            if track_id is not None:
                if not isinstance(track_id, str) or len(track_id) > 512:
                    return self.send_json(400, {"error": "bad_track_id"})
                track_id = track_id or None
            if not audio:
                return self.send_json(400, {"error": "no_audio"})
            h = hashlib.sha256(audio).hexdigest()
            # C1: trust the hash only. A track_id hit for different
            # audio must never be returned for this upload.
            hit = cache_get(h=h)
            if hit:
                hit["cached"] = True
                if track_id:
                    # M3: bind this track_id to the hash so a later
                    # GET /analysis/<track_id> finds it.
                    bound = dict(hit, track_id=track_id, cached=False)
                    cache_put(track_id, h, bound)
                    hit["track_id"] = track_id  # client requires echo
                return self.send_json(200, hit)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
                    f.write(audio)
                    tmp = f.name
                # Free the in-RAM copies before analysis allocates.
                body = audio = None
                if not _analyze_sem.acquire(timeout=ANALYZE_WAIT_S):
                    return self.send_json(503, {"error": "analysis_busy"},
                                          {"Retry-After": 5})
                try:
                    deadline = time.monotonic() + ANALYSIS_DEADLINE_S
                    x = analysis_module().decode(
                        tmp, max_duration=MAX_DURATION,
                        timeout=max(1.0, deadline - time.monotonic()))
                    duration = len(x) / analysis_module().SR
                    if duration > MAX_DURATION:
                        return self.send_json(413, {"error": "too_long",
                                                    "max_s": MAX_DURATION})
                    if duration < MIN_DURATION_S:
                        return self.send_json(422, {"error": "too_short",
                                                    "min_s": MIN_DURATION_S})
                    if analysis_module().rms(x) < RMS_FLOOR:
                        return self.send_json(422, {"error": "silent_audio"})
                    if time.monotonic() >= deadline:
                        return self.send_json(503, {"error": "analysis_timeout"},
                                              {"Retry-After": 5})
                    result = analysis_module().analyze_pcm(x, track_id, deadline=deadline)
                finally:
                    _analyze_sem.release()
                result["audio_sha256"] = h
                result["cached"] = False
                result = sanitize(result)
                cache_put(track_id, h, result)
                return self.send_json(200, result)
            except TimeoutError:
                return self.send_json(503, {"error": "analysis_timeout"},
                                      {"Retry-After": 5})
            except ValueError as e:
                return self.send_json(422, {"error": "undecodable_audio",
                                            "detail": str(e)})
            finally:
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)  # raw audio never stored
        finally:
            _upload_sem.release()

class Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 64
    allow_reuse_address = True

if __name__ == "__main__":
    server = Server(("0.0.0.0", PORT), Handler)  # bind first
    print(f"automix-server on :{PORT}", flush=True)
    # Warm numpy/analysis in background; /health answers meanwhile.
    threading.Thread(target=analysis_module, daemon=True).start()
    server.serve_forever()
