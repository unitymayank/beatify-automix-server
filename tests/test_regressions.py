"""Regression tests for the server audit fixes (C1/M1/M3/M4/M7).

Run: python3 -m unittest tests.test_regressions -v
     (or python3 -m unittest discover -s tests)
"""
import io, json, math, os, sqlite3, struct, sys, tempfile, threading
import unittest, urllib.error, urllib.request, wave
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import analysis
import app


def wav_bytes(seconds=8, bpm=120, base_freq=261.63):
    """Click track + quiet chord, as 16-bit mono WAV bytes."""
    sr = analysis.SR
    x = np.zeros(sr * seconds, dtype=np.float32)
    t, beat_i = 0.5, 0
    while t < seconds - 0.5:
        start = int(t * sr)
        amp = 1.0 if beat_i % 4 == 0 else 0.6
        n = int(0.08 * sr)
        env = np.exp(-np.linspace(0, 6, n)).astype(np.float32)
        tone = np.sin(2 * math.pi * 120 * np.arange(n) / sr).astype(np.float32)
        x[start:start + n] += amp * env * tone
        t += 60.0 / bpm
        beat_i += 1
    tt = np.arange(len(x)) / sr
    for f in (base_freq, base_freq * 1.26, base_freq * 1.5):
        x += 0.05 * np.sin(2 * math.pi * f * tt).astype(np.float32)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(
            struct.pack("<h", int(max(-1, min(1, v)) * 32767)) for v in x))
    return buf.getvalue()


class ServerCase(unittest.TestCase):
    """Real HTTP server on an ephemeral port with a temp cache DB."""

    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.unlink(self.db_path)
        self._old_db, self._old_rate = app.DB, app.RATE
        app.DB, app.RATE = self.db_path, 1000
        app._hits.clear()
        self.srv = app.Server(("127.0.0.1", 0), app.Handler)
        self.port = self.srv.server_address[1]
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        app.DB, app.RATE = self._old_db, self._old_rate
        app._hits.clear()
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(self.db_path + suffix):
                os.unlink(self.db_path + suffix)

    def request(self, method, path, data=None, ctype="audio/wav"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
            headers={"Content-Type": ctype} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def upload(self, track_id, data):
        return self.request("POST", f"/analyze?track_id={track_id}", data)


class C1HashTrustTest(ServerCase):
    def test_upload_never_returns_track_id_hit_for_different_audio(self):
        # Seed a cached analysis under track "victim" for OTHER audio.
        app.cache_put("victim", "0" * 64,
                      {"version": 1, "track_id": "victim", "bpm": 111.0,
                       "audio_sha256": "0" * 64})
        status, body = self.upload("victim", wav_bytes(8, bpm=120))
        self.assertEqual(status, 200)
        # Hash miss => analyzed fresh, not the seeded track_id entry.
        self.assertFalse(body["cached"])
        self.assertNotEqual(body["audio_sha256"], "0" * 64)
        self.assertNotEqual(body["bpm"], 111.0)
        # And the binding now points at the uploaded audio.
        status, got = self.request("GET", "/analysis/victim")
        self.assertEqual(status, 200)
        self.assertEqual(got["audio_sha256"], body["audio_sha256"])


class M3HashHitBindTest(ServerCase):
    def test_hash_hit_binds_new_track_id(self):
        data = wav_bytes(8, bpm=120)
        status, first = self.upload("first-id", data)
        self.assertEqual(status, 200)
        self.assertFalse(first["cached"])
        status, second = self.upload("second-id", data)
        self.assertEqual(status, 200)
        self.assertTrue(second["cached"])
        self.assertEqual(second["track_id"], "second-id")
        # The hash hit must have bound second-id for later GETs.
        status, got = self.request("GET", "/analysis/second-id")
        self.assertEqual(status, 200)
        self.assertEqual(got["audio_sha256"], first["audio_sha256"])
        self.assertEqual(got["bpm"], first["bpm"])


class M1FiniteTest(ServerCase):
    def test_energy_arc_empty_and_short_slices_are_finite(self):
        for energy in ([], [0.5], [0.2, 0.8], [0.1, 0.9, 0.3]):
            arc = analysis.energy_arc(energy, float("nan"))
            json.dumps(arc, allow_nan=False)  # raises on NaN/Infinity
            for key in ("intro", "middle", "outro", "gain_db_to_target"):
                self.assertTrue(math.isfinite(arc[key]), (energy, arc))

    def test_non_finite_sanitized_before_cache(self):
        app.cache_put("nan-track", "f" * 64,
                      {"version": 1, "track_id": "nan-track",
                       "bpm": float("nan"), "loudness": float("-inf"),
                       "energy_curve": [{"time": 0.0, "energy": float("inf")}]})
        hit = app.cache_get(track_id="nan-track")
        json.dumps(hit, allow_nan=False)
        self.assertEqual(hit["bpm"], 0.0)
        self.assertEqual(hit["energy_curve"][0]["energy"], 0.0)
        # The stored payload itself must be strict JSON too.
        conn = sqlite3.connect(self.db_path)
        try:
            raw = conn.execute(
                "SELECT json FROM cache WHERE track_id='nan-track'"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)


class M4VocalSegmentsTest(unittest.TestCase):
    def test_vocal_segments_emit_mean_and_score(self):
        freqs = np.fft.rfftfreq(2048, 1 / analysis.SR)
        mag = np.full((500, 1025), 0.001, dtype=np.float32)
        for h in range(1, 9):  # harmonic stack => vocal-like frames
            mag[:, int(np.argmin(np.abs(freqs - 200 * h)))] = 1.0 / h
        _, segments, _, _ = analysis.vocal_and_key(mag, 10.0, 10)
        self.assertTrue(segments, "expected at least one vocal segment")
        for seg in segments:
            self.assertIn("mean", seg)
            self.assertIn("score", seg)
            self.assertEqual(seg["mean"], seg["score"])


def _clash_track(track_id, camelot="8A", bpm=120, vocal=None, **kw):
    track = {"version": 1, "track_id": track_id, "bpm": bpm,
             "loudness": -12.0, "mix_in": 0, "mix_out": 20,
             "vocal_activity": vocal if vocal is not None else [0.0] * 20,
             "key_detail": {"camelot": camelot}}
    track.update(kw)
    return track


class M7ClashTest(ServerCase):
    def test_camelot_distance_zero_scores_best(self):
        # dist 0 must not be treated as missing (the old `dist or 6`).
        result = analysis.clash_analyses(
            _clash_track("a"), _clash_track("b"), 8)
        self.assertEqual(result["camelot_distance"], 0)
        self.assertEqual(result["overall_score"], 1.0)

    def test_full_windows_only(self):
        # B head shorter than the crossfade: no truncated window.
        with self.assertRaises(ValueError):
            analysis.clash_analyses(
                _clash_track("a"),
                _clash_track("b", vocal=[0.0] * 5), 8)
        # A shorter than the crossfade.
        with self.assertRaises(ValueError):
            analysis.clash_analyses(
                _clash_track("a", vocal=[0.0] * 10),
                _clash_track("b"), 16)

    def test_clash_input_validation(self):
        with self.assertRaises(ValueError):
            analysis.clash_analyses(_clash_track("a"), _clash_track("b"),
                                    float("nan"))
        with self.assertRaises(ValueError):
            analysis.clash_analyses(
                _clash_track("a", vocal=["loud"] * 20), _clash_track("b"), 8)
        with self.assertRaises(ValueError):
            analysis.clash_analyses(
                _clash_track("a", vocal=[float("inf")] * 20),
                _clash_track("b"), 8)

    def test_http_clash_validation_no_exception_leak(self):
        app.cache_put("a", "a" * 64, _clash_track("a"))
        app.cache_put("b", "b" * 64, _clash_track("b"))
        for payload in ({"track_a": "a", "track_b": "b", "crossfade_s": "16"},
                        {"track_a": 123, "track_b": "b"},
                        {"track_a": "a", "track_b": "b", "crossfade_s": 999},
                        {"track_a": "a", "track_b": "b", "crossfade_s": True},
                        ["not", "an", "object"]):
            status, body = self.request(
                "POST", "/clash", json.dumps(payload).encode(),
                ctype="application/json")
            self.assertEqual(status, 400, payload)
            self.assertNotIn("detail", body)
        status, body = self.request(
            "POST", "/clash",
            json.dumps({"track_a": "a", "track_b": "b",
                        "crossfade_s": 8}).encode(),
            ctype="application/json")
        self.assertEqual(status, 200)
        self.assertEqual(body["camelot_distance"], 0)


if __name__ == "__main__":
    unittest.main()
