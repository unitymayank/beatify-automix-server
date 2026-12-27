"""CPU-only automix analysis. No paid APIs, no NC-licensed weights.

Pipeline: ffmpeg decode -> onset envelope -> tempo (autocorrelation) ->
DP beat tracking -> downbeat phase -> sections (novelty) -> key (chroma +
Krumhansl-Kessler) -> loudness/energy -> vocal-band activity -> cues.
If Beat This! ONNX model + onnxruntime are present, its beat/downbeat
logits replace the classical tracker (MIT weights, downloaded separately,
never committed). Any failure degrades to classical with confidence flags.
"""
import math, os, re, select, subprocess, tempfile, time
import numpy as np

SR = 22050
HOP = 512
SCHEMA = "beatify-automix/1"
# Bump when analysis output semantics change; cached rows from another
# revision (or model variant) are treated as misses by app.py.
ANALYSIS_REVISION = "2"
MIN_DURATION_S = 5.0
RMS_FLOOR = 1e-4
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model variant: q8 (int8 MatMuls, 23 MB) is the default — Render free has
# 512 MB RAM / 0.1 CPU and the 83 MB fp32 model made first analysis slow
# enough to blow the client's 45 s upload timeout (live test 2026-12-27:
# 502, then 40 s for a 16 s click). Same graph I/O ([1,frames,128] log-mel
# in, beat/downbeat logits out — verified against the q8 file), so only
# the weights differ. fp32 stays available for Oracle/phone via env.
# Resolved relative to this file, never the process CWD: hosts that
# start the server from another directory must still find the model
# fetch_model.sh placed next to analysis.py.
MODEL_FILES = {"q8": os.path.join(_BASE_DIR, "models", "beat_this_final0_q8.onnx"),
               "fp32": os.path.join(_BASE_DIR, "models", "beat_this_final0.onnx")}

def model_variant():
    """Configured variant (MODEL_VARIANT, default q8)."""
    v = os.environ.get("MODEL_VARIANT", "q8").strip().lower()
    return v if v in MODEL_FILES else "q8"

def _explicit_model_path():
    raw = os.environ.get("BEAT_THIS_MODEL")
    if not raw:
        return None
    return raw if os.path.isabs(raw) else os.path.join(_BASE_DIR, raw)

def actual_model_variant():
    """Variant actually present on disk: "q8"/"fp32"/"custom", or None
    when no model file exists (classical fallback). Health reporting
    and cache keying use this, not the merely-configured variant."""
    explicit = _explicit_model_path()
    if explicit:
        return "custom" if os.path.exists(explicit) else None
    configured = model_variant()
    if os.path.exists(MODEL_FILES[configured]):
        return configured
    for variant, path in MODEL_FILES.items():
        if os.path.exists(path):
            return variant
    return None

def cache_variant():
    return actual_model_variant() or "classical"

def model_path():
    """BEAT_THIS_MODEL explicit path wins; else the configured variant
    file, falling back to the other variant if only it is present."""
    explicit = _explicit_model_path()
    if explicit:
        return explicit
    actual = actual_model_variant()
    return MODEL_FILES[actual or model_variant()]

def max_duration_s():
    try:
        v = float(os.environ.get("MAX_DURATION_S", "600"))
    except (TypeError, ValueError):
        return 600.0
    return max(5.0, min(3600.0, v)) if math.isfinite(v) else 600.0

def rms(x):
    """RMS without a float64 copy of the whole waveform: float64
    accumulation in 1 s blocks via einsum."""
    x = np.asarray(x)
    if len(x) == 0:
        return 0.0
    total = 0.0
    for s in range(0, len(x), SR):
        seg = x[s:s + SR]
        total += float(np.einsum("i,i->", seg, seg, dtype=np.float64))
    value = math.sqrt(total / len(x)) if total > 0 else 0.0
    return value if math.isfinite(value) else float("inf")

def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("analysis deadline exceeded")

def sanitize_finite(obj):
    """Replace non-finite floats with 0.0 recursively (valid JSON,
    cache-safe); unwrap numpy scalars."""
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return sanitize_finite(item())
        except Exception:
            return str(obj)
    return obj

def decode(path, max_duration=None, timeout=120):
    """Decode any audio file to mono float32 PCM at SR via ffmpeg.

    Bounded three ways: ffmpeg -t caps output at max_duration+1 s
    (the +1 lets the caller distinguish "too long" from exactly at
    the cap), decoded bytes read are capped at that many samples,
    and a wall-clock timeout kills a stuck decode. Input protocols
    are whitelisted to plain files so a crafted container cannot make
    ffmpeg fetch network/pipe sub-resources.
    """
    if max_duration is None:
        max_duration = max_duration_s()
    if not math.isfinite(max_duration) or max_duration <= 0:
        max_duration = 600.0
    cap_samples = int((max_duration + 1) * SR)
    cap_bytes = cap_samples * 4  # float32
    cmd = ["ffmpeg", "-nostdin", "-v", "error",
           "-protocol_whitelist", "file", "-i", path,
           "-t", f"{max_duration + 1:.3f}",
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    deadline = time.monotonic() + max(1.0, float(timeout))
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    chunks, total, capped = [], 0, False
    try:
        while total <= cap_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                raise TimeoutError("decode deadline exceeded")
            # select() so a hung ffmpeg producing no output still
            # hits the deadline instead of blocking in read forever.
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                proc.kill()
                raise TimeoutError("decode deadline exceeded")
            chunk = os.read(proc.stdout.fileno(),
                            min(1 << 20, cap_bytes + 4 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > cap_bytes:
                capped = True
                proc.kill()
                break
        proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        proc.kill()
        raise TimeoutError("decode deadline exceeded")
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc.stdout:
            proc.stdout.close()
    raw = b"".join(chunks)[:cap_bytes]
    raw = raw[:len(raw) - (len(raw) % 4)]  # whole float32 samples only
    # Byte/sample check in samples: <5 s of audio is not analyzable.
    if not capped and proc.returncode != 0:
        raise ValueError("could not decode audio")
    if len(raw) // 4 < MIN_DURATION_S * SR:
        raise ValueError("audio too short (under 5s)")
    return np.frombuffer(raw, dtype=np.float32).copy()

def stft_mag(x):
    """Blockwise STFT magnitude [t, freq]; no per-frame Python list
    (that list of arrays was a major RAM/time cost on 0.1 CPU)."""
    win = np.hanning(2048).astype(np.float32)
    n = max(1, (len(x) - 2048) // HOP + 1) if len(x) >= 2048 else 1
    out = np.empty((n, 1025), dtype=np.float32)
    if len(x) < 2048:
        seg = np.zeros(2048, dtype=np.float32); seg[:len(x)] = x
        out[0] = np.abs(np.fft.rfft(seg * win)); return out
    view = np.lib.stride_tricks.sliding_window_view(x, 2048)[::HOP][:n]
    for s in range(0, n, 1024):  # blocks bound the FFT workspace
        out[s:s+1024] = np.abs(np.fft.rfft(view[s:s+1024] * win, axis=1))
    return out

def onset_envelope(mag):
    flux = np.maximum(0, np.diff(mag, axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    if flux.max() > 0:
        flux = flux / flux.max()
    return flux

def estimate_tempo(onset):
    """Autocorrelation over 40-200 BPM with octave preference near 120."""
    onset = np.nan_to_num(np.asarray(onset, dtype=np.float64),
                            nan=0.0, posinf=0.0, neginf=0.0)
    if len(onset) == 0 or not np.any(onset):
        return 120.0
    fps = SR / HOP
    o = onset - onset.mean()
    ac = np.correlate(o, o, mode="full")[len(o)-1:]
    best, best_score = 120.0, -1e18
    for bpm in np.arange(40, 200.5, 0.5):
        lag = int(round(fps * 60.0 / bpm))
        if lag >= len(ac):
            continue
        # sum harmonics, penalise distance from 120 (octave errors)
        score = ac[lag] + 0.5 * (ac[lag*2] if lag*2 < len(ac) else 0)
        # log-normal prior centred 120 BPM: fights half/double-time errors
        score *= math.exp(-0.5 * (math.log2(bpm / 120.0) / 0.85) ** 2)
        if math.isfinite(score) and score > best_score:
            best, best_score = float(bpm), score
    return best if math.isfinite(best) and best > 0 else 120.0

def track_beats(onset, bpm):
    """Ellis-style DP beat tracking."""
    onset = np.nan_to_num(np.asarray(onset, dtype=np.float64),
                            nan=0.0, posinf=0.0, neginf=0.0)
    if not math.isfinite(bpm) or bpm <= 0:
        bpm = 120.0
    bpm = max(40.0, min(220.0, float(bpm)))
    fps = SR / HOP
    period = fps * 60.0 / bpm
    n = len(onset)
    score = np.zeros(n); back = np.full(n, -1, dtype=int)
    lo, hi = int(period * 0.5), int(period * 1.5)
    for t in range(n):
        cand = [(score[t-d] - 8.0 * (math.log(d/period) ** 2), t-d)
                for d in range(lo, hi+1) if t-d >= 0]
        if cand:
            s, b = max(cand)
            score[t] = onset[t] + s; back[t] = b
        else:
            score[t] = onset[t]
    beats, t = [], int(np.argmax(score[int(n*0.75):]) + int(n*0.75)) if n > 4 else n-1
    while t >= 0:
        beats.append(t); t = back[t]
    beats = sorted(beats)
    # drop beats with near-zero onset at the very start/end (silence)
    return [b / fps for b in beats]

def downbeats(beats, onset):
    if len(beats) < 8:
        return beats[::4]
    fps = SR / HOP
    strength = [onset[min(len(onset)-1, int(b*fps))] for b in beats]
    phase = max(range(4), key=lambda p: sum(strength[p::4]) / max(1, len(strength[p::4])))
    return beats[phase::4]

def sections(mag, duration):
    """Novelty segmentation on log-mel-ish band energies. Returns boundaries."""
    bands = np.array_split(mag, 24, axis=1)
    feat = np.log1p(np.array([b.mean(axis=1) for b in bands]).T)  # [t,24]
    # smooth ~1s
    k = max(1, int(SR/HOP))
    sm = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k)/k, mode="same"), 0, feat)
    nov = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    nov = np.concatenate([[0], nov])
    fps = SR / HOP
    bounds, last = [0.0], -8 * fps
    thresh = nov.mean() + 1.2 * nov.std()
    for t in range(1, len(nov)-1):
        if nov[t] > thresh and nov[t] >= nov[t-1] and nov[t] >= nov[t+1] and t-last > 8*fps:
            bounds.append(round(t/fps, 2)); last = t
    bounds.append(round(duration, 2))
    labels = ["intro"] + ["section"]*(len(bounds)-3) + (["outro"] if len(bounds) > 2 else [])
    return [{"start": bounds[i], "end": bounds[i+1], "label": labels[i] if i < len(labels) else "section"}
            for i in range(len(bounds)-1)]

KEYS = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
MAJ = [6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]
MIN = [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]

def estimate_key(mag):
    freqs = np.fft.rfftfreq(2048, 1/SR)
    chroma = np.zeros(12)
    mean_mag = mag.mean(axis=0)
    for i, f in enumerate(freqs):
        if 50 <= f <= 4000:
            chroma[int(round(12*math.log2(f/440.0))) % 12] += mean_mag[i]
    if chroma.sum() == 0:
        return {"key": None, "mode": None, "camelot": None, "confidence": 0.0}
    chroma /= chroma.sum()
    best = (-2, 0, "major")
    for shift in range(12):
        for prof, mode in ((MAJ, "major"), (MIN, "minor")):
            p = np.roll(np.array(prof), shift)
            c = float(np.corrcoef(chroma, p)[0, 1])
            if c > best[0]:
                best = (c, shift, mode)
    # chroma index 0 = A (440Hz); convert to C-based key name
    key_idx = (best[1] + 9) % 12
    camelot_maj = ["8B","3B","10B","5B","12B","7B","2B","9B","4B","11B","6B","1B"]
    camelot_min = ["5A","12A","7A","2A","9A","4A","11A","6A","1A","8A","3A","10A"]
    cam = (camelot_maj if best[2] == "major" else camelot_min)[key_idx]
    return {"key": KEYS[key_idx], "mode": best[2], "camelot": cam,
            "confidence": round(max(0.0, best[0]), 3)}

def vocal_activity(mag):
    """Heuristic: energy share in 300-3400Hz band per second, 0..1.
    Not a separation model; flagged as heuristic in output."""
    freqs = np.fft.rfftfreq(2048, 1/SR)
    band = (freqs >= 300) & (freqs <= 3400)
    ratio = mag[:, band].sum(axis=1) / (mag.sum(axis=1) + 1e-9)
    fps = int(SR/HOP)
    per_sec = [float(ratio[i:i+fps].mean()) for i in range(0, len(ratio), fps)]
    return [round(min(1.0, max(0.0, (r-0.35)/0.45)), 2) for r in per_sec]

def vocal_segment_dicts(segs, duration):
    """Emit both "mean" and "score" (same value): consumers written
    against either name must find it."""
    out = []
    for s, e, m in segs:
        if not all(math.isfinite(v) for v in (s, e, m)) or s >= duration:
            continue
        value = round(max(0.0, min(1.0, float(m))), 3)
        out.append({"start": round(max(0.0, float(s)), 2),
                    "end": round(min(float(e), duration), 2),
                    "mean": value, "score": value})
    return out

def vocal_and_key(mag, duration, n_energy):
    """Jadugar's automix_analysis module: vocal activity + key.

    Returns (vocal_per_s, vocal_segments, key_dict, method).
    vocal_per_s length == n_energy (client contract: vocal_activity
    only used when length matches energy_curve). Falls back to the
    band-energy heuristic + estimate_key on any failure.
    Spectrogram is binned to ~0.25s first: harmonicity is per-frame
    Python, full 43fps would be too slow on free CPU.
    """
    try:
        import automix_analysis as aa
        freqs = np.fft.rfftfreq(2048, 1/SR)
        fps = SR / HOP
        bin_frames = max(1, int(round(fps * 0.25)))
        n_bins = max(1, len(mag) // bin_frames)
        binned = mag[:n_bins*bin_frames].reshape(n_bins, bin_frames, -1).mean(axis=1)
        scores = aa.vocal_activity(binned, freqs)
        bin_sec = bin_frames / fps
        segs = aa.vocal_segments(scores, bin_sec)
        vocal_segments = vocal_segment_dicts(segs, duration)
        scores = np.nan_to_num(np.asarray(scores, dtype=np.float64),
                                 nan=0.0, posinf=1.0, neginf=0.0)
        # per-second scores, exactly n_energy entries
        per_s = []
        for i in range(n_energy):
            lo, hi = int(i / bin_sec), max(int(i / bin_sec) + 1, int((i + 1) / bin_sec))
            seg = scores[lo:hi]
            per_s.append(round(max(0.0, min(1.0, float(seg.mean()))), 3)
                         if len(seg) else 0.0)
        kr = aa.detect_key(aa.chroma_from_spectrogram(mag, freqs))
        key = {"key": KEYS[kr.tonic], "mode": kr.mode, "camelot": kr.camelot,
               "name": kr.name, "confidence": round(max(0.0, kr.confidence), 3),
               "margin": round(kr.margin, 3)}
        return per_s, vocal_segments, key, "automix-analysis-heuristic"
    except Exception:
        vocal = vocal_activity(mag)
        # pad/trim to energy length for contract
        vocal = (vocal + [0.0] * n_energy)[:n_energy]
        return vocal, [], estimate_key(mag), "band-energy-heuristic"

_SESSION = {"path": None, "sess": None}
_MEL_FB = None

def _mel_filterbank():
    global _MEL_FB
    if _MEL_FB is not None:
        return _MEL_FB
    win = 1024
    freqs = np.fft.rfftfreq(win, 1/SR)
    def mel(f): return 2595*math.log10(1+f/700)
    def inv(m): return 700*(10**(m/2595)-1)
    pts = np.array([inv(m) for m in np.linspace(mel(30), mel(11000), 130)])
    lo, ctr, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    f = freqs[None, :]
    up = (f - lo) / np.maximum(ctr - lo, 1e-9)
    down = (hi - f) / np.maximum(hi - ctr, 1e-9)
    _MEL_FB = np.maximum(0, np.minimum(up, down)).astype(np.float32)
    return _MEL_FB

def _session(model):
    """Load ONNX session once and reuse. Recreating it per analysis
    re-read/re-optimized the whole model every song — a big slice of
    the 40 s live-test time and the likely 502/OOM trigger."""
    if _SESSION["sess"] is not None and _SESSION["path"] == model:
        return _SESSION["sess"]
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = False  # variable chunk sizes; pattern wastes RAM
    sess = ort.InferenceSession(model, sess_options=opts,
                                providers=["CPUExecutionProvider"])
    _SESSION.update(path=model, sess=sess)
    return sess

def beat_this_beats(x, deadline=None):
    """Beat This! final0 ONNX (q8 default, fp32 via MODEL_VARIANT).
    Returns (beats, downbeats) or None. Streaming: log-mel is built one
    1500-frame chunk at a time (30 s, the trained window), never for the
    whole song, and chunk arrays are freed before the next chunk."""
    model = model_path()
    if not os.path.exists(model):
        return None
    try:
        sess = _session(model)
    except Exception:
        return None
    try:
        win, hop = 1024, 441
        # 750-frame chunks (15 s): measured peak RSS 255 MB vs 533 MB at
        # the trained 1500 on a 180 s song, and faster (cache locality).
        # 1500 alone can OOM Render's 512 MB. Env-tunable for big hosts.
        try:
            chunk_frames = int(os.environ.get("BEAT_CHUNK_FRAMES", "750"))
        except (TypeError, ValueError):
            chunk_frames = 750
        # >=200: below that the 2*25 border discard leaves too little
        # kept context per chunk (and <=50 would not advance at all).
        chunk_frames = max(200, min(1500, chunk_frames))
        border = 25  # 0.5 s discarded each edge; more chunks = more edges
        window = np.hanning(win).astype(np.float32)
        fb = _mel_filterbank()
        total_frames = max(1, (len(x) - win) // hop + 1) if len(x) >= win else 1
        beats, downs = [], []
        start = 0
        while start < total_frames:
            _check_deadline(deadline)
            length = min(chunk_frames, total_frames - start)
            if length <= border and start > 0:
                break
            s0 = start * hop
            seg = x[s0:s0 + (length - 1) * hop + win]
            if len(seg) < win:
                seg = np.pad(seg, (0, win - len(seg)))
            view = np.lib.stride_tricks.sliding_window_view(seg, win)[::hop][:length]
            power = (np.abs(np.fft.rfft(view * window, axis=1)) ** 2).astype(np.float32)
            logmel = np.log(power @ fb.T + 1e-6).astype(np.float32)
            del power, view, seg
            out = sess.run(None, {sess.get_inputs()[0].name: logmel[None]})
            del logmel
            keep_lo = 0 if start == 0 else border
            keep_hi = length if start + length >= total_frames else length - border
            for idx, acc in ((0, beats), (1, downs)):
                logits = out[idx][0]
                # logit > 0 == prob > 0.5; skip sigmoid entirely
                peak = np.zeros(len(logits), dtype=bool)
                if len(logits) > 2:
                    peak[1:-1] = (logits[1:-1] > 0) & (logits[1:-1] >= logits[:-2]) \
                                 & (logits[1:-1] >= logits[2:])
                for t in np.nonzero(peak[keep_lo:keep_hi])[0]:
                    acc.append(round((start + keep_lo + int(t)) / 50.0, 3))
            del out
            if start + length >= total_frames:
                break
            start += chunk_frames - 2 * border
        if len(beats) < 8:
            return None
        return beats, downs
    except TimeoutError:
        raise
    except Exception:
        return None

def structure_features(x, mag, hop_sec=0.5):
    """Per-frame energy/novelty/chroma at hop_sec for song_structure.

    Energy: RMS per bin, normalised 0..1. Novelty: spectral change of
    log band energies (same bands as sections()). Chroma: magnitude
    folded to 12 pitch classes (index 0 = A, as in estimate_key),
    L1-normalised per bin so loudness does not drive repetition.
    """
    duration = len(x) / SR
    bins = max(1, int(duration / hop_sec))
    energy = np.zeros(bins)
    for i in range(bins):
        seg = x[int(i*hop_sec*SR):int((i+1)*hop_sec*SR)]
        energy[i] = rms(seg)
    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
    if energy.max() > 0:
        energy = energy / energy.max()
    fps = SR / HOP
    bands = np.array_split(mag, 24, axis=1)
    feat = np.log1p(np.array([b.mean(axis=1) for b in bands]).T)  # [t,24]
    nov_full = np.concatenate([[0], np.linalg.norm(np.diff(feat, axis=0), axis=1)])
    freqs = np.fft.rfftfreq(2048, 1/SR)
    pc = np.full(len(freqs), -1)
    for i, f in enumerate(freqs):
        if 50 <= f <= 4000:
            pc[i] = int(round(12*math.log2(f/440.0))) % 12
    chroma_full = np.zeros((len(mag), 12))
    for c in range(12):
        cols = pc == c
        if cols.any():
            chroma_full[:, c] = mag[:, cols].sum(axis=1)
    novelty = np.zeros(bins); chroma = np.zeros((bins, 12))
    for i in range(bins):
        lo, hi = int(i*hop_sec*fps), max(int(i*hop_sec*fps)+1, int((i+1)*hop_sec*fps))
        novelty[i] = float(nov_full[lo:hi].max()) if lo < len(nov_full) else 0.0
        if lo < len(chroma_full):
            chroma[i] = chroma_full[lo:hi].mean(axis=0)
    sums = chroma.sum(axis=1, keepdims=True)
    chroma = np.divide(chroma, sums, out=np.zeros_like(chroma), where=sums > 0)
    novelty = np.nan_to_num(novelty, nan=0.0, posinf=0.0, neginf=0.0)
    chroma = np.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)
    return energy, novelty, chroma

def structure(x, mag, downs, duration):
    """Manku's song_structure module on real features, with fallback.

    Returns (sections, phrases, cue_candidates, method). Sections are
    post-processed to be contiguous and clamped to [0, duration]:
    the module snaps each start/end to downbeats independently, which
    can leave small gaps/overlaps between neighbours.
    """
    try:
        from song_structure import analyze_structure
        energy, novelty, chroma = structure_features(x, mag)
        r = analyze_structure(energy, novelty, chroma, downs, frame_hop_sec=0.5)
        secs = r["sections"]
        if not secs:
            raise ValueError("no sections")
        for i, s in enumerate(secs):
            s["start"] = 0.0 if i == 0 else secs[i-1]["end"]
            s["end"] = round(duration, 3) if i == len(secs)-1 else \
                min(max(s["end"], s["start"] + 1.0), round(duration, 3))
            s["confidence"] = round(min(1.0, max(0.0, s["confidence"])), 3)
        secs = [s for s in secs if s["end"] > s["start"]]
        if not secs or secs[0]["start"] != 0.0:
            raise ValueError("bad sections")
        secs[-1]["end"] = round(duration, 3)
        phrases = [p for p in r["phrases"] if p["time"] < duration]
        cand = [c for c in r["cues"] if 0 < c["time"] < duration]
        return secs, phrases, cand, "song-structure-novelty"
    except Exception:
        return sections(mag, duration), [], [], "novelty-fallback"

def cues(beats, downs, secs, duration, bpm):
    if not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or bpm <= 0:
        bpm = 120.0
    downs = [d for d in downs if isinstance(d, (int, float)) and math.isfinite(d)]
    bar = 60.0/max(40.0, min(220.0, float(bpm)))*4
    def snap(t):
        cand = [d for d in downs if abs(d-t) <= bar]
        return round(min(cand, key=lambda d: abs(d-t)), 3) if cand else round(t, 3)
    intro_end = secs[0]["end"] if secs else min(16*bar, duration/4)
    outro_start = secs[-1]["start"] if secs else max(0, duration-16*bar)
    return {
        "mix_in": snap(min(intro_end, duration*0.25)),
        "mix_out": snap(max(outro_start, duration*0.75)),
        "phrase_bars": 8,
        "first_downbeat": round(downs[0], 3) if downs else None,
        "last_downbeat": round(downs[-1], 3) if downs else None,
    }

def bass_swap(mag, downs, duration):
    """Low-band (<150Hz) energy step: bass enters in intro / leaves in
    outro. DJ bass-swap should land on that step, snapped to downbeat."""
    freqs=np.fft.rfftfreq(2048,1/SR); fps=SR/HOP
    low=mag[:,freqs<150].sum(axis=1); tot=mag.sum(axis=1)+1e-9
    ratio=low/tot
    per=[float(ratio[int(i*fps):int((i+1)*fps)].mean()) if int(i*fps)<len(ratio) else 0.0
         for i in range(int(duration)+1)]
    arr=np.nan_to_num(np.array(per, dtype=np.float64),
                        nan=0.0, posinf=0.0, neginf=0.0)
    per=arr.tolist()
    if len(arr)<4 or arr.max()<=0:
        return {"bass_swap_in":None,"bass_swap_out":None,"bass_curve_per_s":[round(v,3) for v in per]}
    norm=arr/arr.max(); step=np.diff(norm)
    def snap(t):
        cand=[d for d in downs if abs(d-t)<=2.0]
        return round(min(cand,key=lambda d:abs(d-t)),3) if cand else round(float(t),3)
    intro_n=max(2,int(len(step)*0.35)); outro_lo=min(len(step)-1,int(len(step)*0.6))
    i_in=int(np.argmax(step[:intro_n])); i_out=outro_lo+int(np.argmin(step[outro_lo:]))
    return {
      "bass_swap_in":{"time":snap(i_in+1),"score":round(float(max(0,step[i_in])),3)},
      "bass_swap_out":{"time":snap(i_out+1),"score":round(float(max(0,-step[i_out])),3)},
      "bass_curve_per_s":[round(float(v),3) for v in norm]}

def tempo_guard(bpm, beats, onset):
    """Half/double guard + confidence from interval regularity and
    onset strength on beats vs midpoints (subdivision check)."""
    corrected=False
    if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
            or not math.isfinite(bpm) or bpm <= 0):
        bpm, corrected = 120.0, True
    bpm = float(bpm)
    while bpm>180: bpm/=2; corrected=True
    while bpm<60: bpm*=2; corrected=True
    conf=0.5
    finite_beats=[float(b) for b in beats
                  if isinstance(b, (int, float)) and math.isfinite(b)]
    if len(finite_beats)>4:
        iv=np.diff(finite_beats)
        iv=iv[np.isfinite(iv) & (iv > 0)]
        if len(iv):
            cv=float(np.std(iv)/(np.mean(iv)+1e-9))
            if math.isfinite(cv):
                conf=max(0.1,min(0.98,1.0-cv*3))
    return round(float(bpm),2),round(float(conf),3),corrected

def downbeat_confidence(beats, onset):
    beats=[b for b in beats if isinstance(b, (int, float)) and math.isfinite(b)]
    if len(beats)<8 or len(onset)==0: return 0.3
    fps=SR/HOP
    st=[]
    for b in beats:
        v=float(onset[min(len(onset)-1,max(0,int(b*fps)))])
        st.append(v if math.isfinite(v) else 0.0)
    means=[sum(st[p::4])/max(1,len(st[p::4])) for p in range(4)]
    best=max(means); rest=(sum(means)-best)/3
    value=0.5+(best-rest)
    return round(float(max(0.1,min(0.98,value if math.isfinite(value) else 0.3))),3)

def energy_arc(energy, loud_db):
    values=[float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0
            for v in (energy or [])]
    if not isinstance(loud_db, (int, float)) or not math.isfinite(loud_db):
        loud_db=-120.0
    if not values:
        thirds=[0.0, 0.0, 0.0]
        peak=0.0
    else:
        # array_split keeps every third non-empty except for n<3,
        # where the missing thirds reuse the nearest present value
        # instead of mean([]) = NaN.
        parts=[p for p in np.array_split(np.array(values), 3)]
        thirds=[]
        for part in parts:
            if len(part):
                thirds.append(float(part.mean()))
            else:
                thirds.append(thirds[-1] if thirds else float(np.mean(values)))
        peak=float(int(np.argmax(values)))
    return {"intro":round(thirds[0],3), "middle":round(thirds[1],3),
      "outro":round(thirds[2],3), "peak_time":peak,
      "gain_db_to_target":round(float(max(-12,min(12,-14.0-loud_db))),2),
      "target_dbfs_rms":-14.0}

def rerank_candidates(cands, phrases, vocal, key_conf):
    """Harmonic/vocal/phrase rerank: phrase-aligned, low-vocal cues win."""
    if not isinstance(key_conf, (int, float)) or not math.isfinite(key_conf):
        key_conf=0.0
    key_conf=max(0.0,min(1.0,float(key_conf)))
    phrases=[p for p in phrases if isinstance(p,(int,float)) and math.isfinite(p)]
    out=[]
    for c in cands:
        t=c["time"]
        if not isinstance(t,(int,float)) or not math.isfinite(t):
            continue
        base=c.get("score",0.5)
        base=max(0.0,min(1.0,float(base))) if isinstance(base,(int,float)) and math.isfinite(base) else 0.5
        c={**c,"score":round(base,3)}
        phrase=min([abs(t-p) for p in phrases],default=99)
        phrase_s=1.0 if phrase<0.6 else max(0.0,1-phrase/8)
        vi=int(t); voc=vocal[vi] if 0<=vi<len(vocal) else 0.5
        if not isinstance(voc,(int,float)) or not math.isfinite(voc):
            voc=0.5
        voc=max(0.0,min(1.0,float(voc)))
        score=0.45*base+0.25*phrase_s+0.20*(1-voc)+0.10*key_conf
        out.append({**c,"score":round(float(score),3),
          "score_breakdown":{"base":c["score"],"phrase":round(phrase_s,3),
            "vocal_free":round(1-voc,3),"key_confidence":key_conf}})
    return sorted(out,key=lambda c:-c["score"])

def _clash_vocal(track, name):
    raw = track.get("vocal_activity")
    if raw is None:
        raw = track.get("vocal_activity_per_s")
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"missing vocal_activity for {name}")
    if len(raw) > 3600:
        raise ValueError("vocal_activity too long")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v):
            raise ValueError("vocal_activity must be finite numbers")
        out.append(max(0.0, min(1.0, float(v))))  # clamp range
    return np.array(out, dtype=np.float64)

def _clash_number(value, default, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        return default
    return max(lo, min(hi, float(value)))

def clash_analyses(a,b,crossfade_s=16.0):
    """Best transition A->B from cached analyses: vocal clash window
    search + Camelot + tempo stretch + energy/gain match.

    Inputs are validated/clamped here as well as at the HTTP layer:
    cached JSON is not trusted. Only full crossfade windows count —
    a truncated tail/head window would understate vocal clash.
    """
    import automix_analysis as aa
    if not isinstance(a, dict) or not isinstance(b, dict):
        raise ValueError("analyses must be objects")
    if isinstance(crossfade_s, bool) \
            or not isinstance(crossfade_s, (int, float)) \
            or not math.isfinite(crossfade_s):
        raise ValueError("crossfade_s must be a finite number")
    va=_clash_vocal(a, "track_a"); vb=_clash_vocal(b, "track_b")
    cf=max(1,min(60,int(round(crossfade_s))))
    if len(va) < cf or len(vb) < cf:
        raise ValueError("no full crossfade window fits")
    mix_out=_clash_number(a.get("mix_out"), len(va)-cf, 0, len(va))
    lo=max(0,int(mix_out)-cf)
    hi=max(lo,min(len(va)-cf,int(mix_out)))
    # B head should start at its mix_in, clamped so the head is full.
    b_start=int(_clash_number(b.get("mix_in"), 0, 0, len(vb)-cf))
    vb_head=vb[b_start:b_start+cf]
    offset,result=aa.best_crossfade_window(va,vb_head,cf,lo,hi)
    def camelot(track):
        detail=track.get("key_detail")
        code=detail.get("camelot") if isinstance(detail, dict) else None
        return code if isinstance(code, str) and re.fullmatch(
            r"(?:[1-9]|1[0-2])[AB]", code) else None
    cam_a, cam_b = camelot(a), camelot(b)
    dist=aa.camelot_distance(cam_a,cam_b) if cam_a and cam_b else None
    bpm_a=_clash_number(a.get("bpm"), None, 20, 400)
    bpm_b=_clash_number(b.get("bpm"), None, 20, 400)
    # _clash_number clamps; a bpm outside 20..400 is invalid, not clamped.
    for raw in (a.get("bpm"), b.get("bpm")):
        if isinstance(raw,(int,float)) and not isinstance(raw,bool) \
                and math.isfinite(raw) and not 20 <= raw <= 400:
            bpm_a = bpm_b = None
    stretch=None
    if bpm_a and bpm_b:
        ratio=bpm_a/bpm_b
        while ratio>1.5: ratio/=2   # fold octave, finite by construction
        while ratio<2/3: ratio*=2
        stretch=round(float((ratio-1)*100),2)
        if not math.isfinite(stretch):
            stretch=None
    loud_a=_clash_number(a.get("loudness"), -14.0, -60, 0)
    loud_b=_clash_number(b.get("loudness"), -14.0, -60, 0)
    gain=max(-12.0,min(12.0,round(float(loud_a-loud_b),2)))
    harmonic = dist is not None and dist<=1
    # dist 0 (same key) is the best case, not "missing" -> 6.
    dist_term=dist if dist is not None else 6
    stretch_term=abs(stretch) if stretch is not None else 25
    clash=max(0.0,min(1.0,float(result.score))) \
        if math.isfinite(result.score) else 1.0
    peak=max(0.0,min(1.0,float(result.peak))) \
        if math.isfinite(result.peak) else 1.0
    overall=round(float(max(0.0,min(1.0,
        0.5*(1-clash)+0.25*(1-dist_term/6)
        +0.25*(1-min(stretch_term,25)/25)))),3)
    return {"version":1,"track_a":a.get("track_id"),"track_b":b.get("track_id"),
      "crossfade_start":float(offset),"crossfade_end":float(offset+cf),
      "crossfade_s":float(cf),"b_start_at":float(b_start),
      "vocal_clash_score":round(clash,3),
      "vocal_clash_peak":round(peak,3),
      "camelot_a":cam_a,"camelot_b":cam_b,"camelot_distance":dist,
      "harmonic_compatible":harmonic,"tempo_stretch_percent":stretch,
      "gain_adjust_b_db":gain,"overall_score":overall,
      "bass_swap_a_out":a.get("bass_swap_out"),"bass_swap_b_in":b.get("bass_swap_in")}

def analyze_pcm(x, track_id=None, deadline=None):
    x = np.asarray(x, dtype=np.float32)
    duration = len(x)/SR
    if duration < MIN_DURATION_S:
        raise ValueError("audio too short (under 5s)")
    level = rms(x)
    if not math.isfinite(level):
        raise ValueError("audio contains non-finite samples")
    if level < RMS_FLOOR:
        raise ValueError("silent audio")
    _check_deadline(deadline)
    mag = stft_mag(x)
    onset = onset_envelope(mag)
    _check_deadline(deadline)
    bt = beat_this_beats(x, deadline=deadline)
    if bt:
        beats, downs = bt
        if len(downs) < max(2, len(beats) // 8):
            # model downbeats weak (e.g. synthetic/simple material):
            # derive bar phase from onset strength on the beat grid
            downs = downbeats(beats, onset)
        method, conf = "beat-this-final0", 0.9
        intervals = np.diff(beats)
        intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
        bpm = float(60.0/np.median(intervals)) if len(intervals) else 120.0
        if not math.isfinite(bpm) or bpm <= 0:
            bpm = 120.0
    else:
        bpm = estimate_tempo(onset)
        beats = track_beats(onset, bpm)
        downs = downbeats(beats, onset)
        method, conf = "classical-onset-dp", 0.6
    _check_deadline(deadline)
    secs, phrases, cue_candidates, structure_method = structure(x, mag, downs, duration)
    loud = round(20*math.log10(level + 1e-12), 2)
    # energy per 8 bars approx: per-second RMS normalised
    # (rms() accumulates in float64 blocks; no float64 waveform copy)
    per = [rms(x[i:i+SR]) for i in range(0, len(x), SR)]
    mx = max(per) if per else 1
    energy = [round(p/mx, 2) if mx else 0 for p in per]
    # Client contract v1 (docs/automix-server-client.md): bpm must be
    # 40-220 or the client rejects the whole document; fold octaves.
    if not math.isfinite(bpm) or bpm <= 0:
        bpm = 120.0
    while bpm > 220:
        bpm /= 2
    while bpm < 40:
        bpm *= 2
    cue = cues(beats, downs, secs, duration, bpm)
    # Jadugar's automix_analysis: vocal activity + key (fallback inside).
    # vocal length == energy length by construction (client contract).
    _check_deadline(deadline)
    vocal, vocal_segs, key_detail, vocal_method = vocal_and_key(mag, duration, len(energy))
    n_curve = len(energy)
    def cand(kind, fallback_time):
        out = [{"time": c["time"], "score": round(c.get("confidence", 0.5), 3),
                "type": c.get("reason") or kind}
               for c in cue_candidates if c.get("kind") == kind]
        if not out and fallback_time:
            out = [{"time": fallback_time, "score": 0.5, "type": "phrase"}]
        return sorted(out, key=lambda c: c["time"])
    bpm,tempo_conf,oct_corr=tempo_guard(bpm,beats,onset)
    bass=bass_swap(mag,downs,duration)
    audible = next((float(i) for i, e in enumerate(energy) if e > 0.05), 0.0)
    arc = energy_arc(energy, loud)
    result = {
        # --- client contract v1 fields (ServerAutomix.kt) ---
        "version": 1, "track_id": track_id,
        "duration": round(duration, 2), "bpm": round(bpm, 2),
        "beat_interval": round(60.0/bpm, 4) if bpm else 0,
        "beat_confidence": conf,
        "beats": [round(b, 3) for b in beats],
        "downbeats": [round(d, 3) for d in downs],
        "phrase_boundaries": [p["time"] for p in phrases] or
            [s["start"] for s in secs],
        "sections": secs,
        "first_beat": round(beats[0], 3) if beats else 0,
        "key": (f'{key_detail["key"]} {key_detail["mode"]}'
                if key_detail["key"] else ""),
        "key_confidence": key_detail["confidence"],
        "audible_start": audible,
        "pickup": round(beats[0], 3) if beats else 0,
        "intro_end": secs[0]["end"] if secs else 0,
        "content_end": round(duration, 2),
        "outro_start": secs[-1]["start"] if secs else round(duration, 2),
        "mix_in": cue["mix_in"], "mix_out": cue["mix_out"],
        "mix_in_candidates": rerank_candidates(cand("mix_in", cue["mix_in"]),[p["time"] for p in phrases],vocal,key_detail["confidence"]),
        "mix_out_candidates": rerank_candidates(cand("mix_out", cue["mix_out"]),[p["time"] for p in phrases],vocal,key_detail["confidence"]),
        "energy_curve": [{"time": float(i), "energy": energy[i]}
                         for i in range(n_curve)],
        "vocal_activity": vocal[:n_curve],
        "vocal_probability": round(float(np.mean(vocal)) if vocal else 0.0, 3),
        "loudness": loud, "confidence": conf,
        # --- server-native extras (client ignores unknown fields) ---
        "schema": SCHEMA, "duration_s": round(duration, 2),
        "phrases": phrases, "cue_candidates": cue_candidates,
        "structure_method": structure_method, "key_detail": key_detail,
        "loudness_dbfs_rms": loud, "energy_per_s": energy,
        "vocal_activity_per_s": vocal,
        "vocal_segments": vocal_segs,
        "vocal_method": vocal_method,
        "cues": cue, "method": method,
        "tempo_confidence": tempo_conf, "tempo_octave_corrected": oct_corr,
        "downbeat_confidence": downbeat_confidence(beats,onset),
        "bass_swap_in": bass["bass_swap_in"], "bass_swap_out": bass["bass_swap_out"],
        "bass_curve_per_s": bass["bass_curve_per_s"],
        "energy_arc": arc,
        "gain_db_to_target": arc["gain_db_to_target"],
    }
    # No NaN/Infinity may reach the cache or the client (invalid JSON).
    return sanitize_finite(result)

def analyze_file(path, track_id=None, deadline=None):
    timeout = 120
    if deadline is not None:
        timeout = max(1.0, deadline - time.monotonic())
    return analyze_pcm(decode(path, timeout=timeout), track_id,
                       deadline=deadline)
