import json, math, os, sys, threading, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import analysis

def click_track(bpm=120, seconds=32, sr=analysis.SR):
    x = np.zeros(sr*seconds, dtype=np.float32)
    interval = 60.0/bpm
    t = 0.5
    beat_i = 0
    while t < seconds-0.5:
        start = int(t*sr)
        # kick-like burst; downbeat louder every 4
        amp = 1.0 if beat_i % 4 == 0 else 0.6
        n = int(0.08*sr)
        env = np.exp(-np.linspace(0, 6, n)).astype(np.float32)
        tone = np.sin(2*math.pi*120*np.arange(n)/sr).astype(np.float32)
        x[start:start+n] += amp*env*tone
        t += interval; beat_i += 1
    # add quiet chord pad (C major) for key detection
    tt = np.arange(len(x))/sr
    for f in (261.63, 329.63, 392.0):
        x += 0.05*np.sin(2*math.pi*f*tt).astype(np.float32)
    return x

def test_synthetic_bpm_and_beats():
    r = analysis.analyze_pcm(click_track(120), "test120")
    assert abs(r["bpm"]-120) <= 6 or abs(r["bpm"]-60) <= 3 or abs(r["bpm"]-240) <= 12, r["bpm"]
    assert len(r["beats"]) >= 40, len(r["beats"])
    assert len(r["downbeats"]) >= 8
    assert r["schema"] == "beatify-automix/1"
    assert r["cues"]["mix_in"] < r["cues"]["mix_out"]
    assert len(json.dumps(r)) < 50_000

def test_sections_and_key_shape():
    r = analysis.analyze_pcm(click_track(100, 24), "t2")
    assert r["sections"] and r["sections"][0]["start"] == 0.0
    assert r["key_detail"]["camelot"] is None or r["key_detail"]["camelot"][-1] in "AB"
    assert isinstance(r["key"], str)
    assert len(r["vocal_activity_per_s"]) >= 20
    assert r["method"] in ("classical-onset-dp", "beat-this-final0")

def test_http_health_cache_and_upload(tmp_path=None):
    os.environ["CACHE_DB"] = "/tmp/automix-test-cache.db"
    if os.path.exists("/tmp/automix-test-cache.db"):
        os.unlink("/tmp/automix-test-cache.db")
    import importlib, app
    importlib.reload(app)
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert json.load(resp)["ok"] is True
        # write wav via ffmpeg-less minimal WAV
        import wave, struct
        path = "/tmp/click.wav"
        x = click_track(120, 16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(analysis.SR)
            w.writeframes(b"".join(struct.pack("<h", int(max(-1,min(1,v))*32767)) for v in x))
        data = open(path, "rb").read()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/analyze?track_id=abc123",
                                     data=data, headers={"Content-Type": "audio/wav"})
        with urllib.request.urlopen(req) as resp:
            r = json.load(resp)
        assert r["cached"] is False and abs(r["bpm"]-120) <= 8
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/analysis/abc123") as resp:
            r2 = json.load(resp)
        assert r2["cached"] is True and r2["bpm"] == r["bpm"]
    finally:
        srv.shutdown()

if __name__ == "__main__":
    test_synthetic_bpm_and_beats(); print("ok synthetic")
    test_sections_and_key_shape(); print("ok sections/key")
    test_http_health_cache_and_upload(); print("ok http/cache")
    print("3/3 passed")
