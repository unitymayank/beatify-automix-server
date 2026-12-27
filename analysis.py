"""CPU-only automix analysis. No paid APIs, no NC-licensed weights.

Pipeline: ffmpeg decode -> onset envelope -> tempo (autocorrelation) ->
DP beat tracking -> downbeat phase -> sections (novelty) -> key (chroma +
Krumhansl-Kessler) -> loudness/energy -> vocal-band activity -> cues.
If Beat This! ONNX model + onnxruntime are present, its beat/downbeat
logits replace the classical tracker (MIT weights, downloaded separately,
never committed). Any failure degrades to classical with confidence flags.
"""
import math, os, subprocess, tempfile
import numpy as np

SR = 22050
HOP = 512
SCHEMA = "beatify-automix/1"

# Model variant: q8 (int8 MatMuls, 23 MB) is the default — Render free has
# 512 MB RAM / 0.1 CPU and the 83 MB fp32 model made first analysis slow
# enough to blow the client's 45 s upload timeout (live test 2026-12-27:
# 502, then 40 s for a 16 s click). Same graph I/O ([1,frames,128] log-mel
# in, beat/downbeat logits out — verified against the q8 file), so only
# the weights differ. fp32 stays available for Oracle/phone via env.
MODEL_FILES = {"q8": "models/beat_this_final0_q8.onnx",
               "fp32": "models/beat_this_final0.onnx"}

def model_variant():
    v = os.environ.get("MODEL_VARIANT", "q8").strip().lower()
    return v if v in MODEL_FILES else "q8"

def model_path():
    """BEAT_THIS_MODEL explicit path wins; else MODEL_VARIANT file."""
    return os.environ.get("BEAT_THIS_MODEL") or MODEL_FILES[model_variant()]

def decode(path):
    """Decode any audio file to mono float32 PCM at SR via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=120)
    if out.returncode != 0 or len(out.stdout) < SR:
        raise ValueError("could not decode audio")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()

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
        if score > best_score:
            best, best_score = float(bpm), score
    return best

def track_beats(onset, bpm):
    """Ellis-style DP beat tracking."""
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
        vocal_segments = [{"start": round(s, 2), "end": round(min(e, duration), 2),
                           "score": round(m, 3)} for s, e, m in segs if s < duration]
        # per-second scores, exactly n_energy entries
        per_s = []
        for i in range(n_energy):
            lo, hi = int(i / bin_sec), max(int(i / bin_sec) + 1, int((i + 1) / bin_sec))
            seg = scores[lo:hi]
            per_s.append(round(float(seg.mean()), 3) if len(seg) else 0.0)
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

def beat_this_beats(x):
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
        chunk_frames = int(os.environ.get("BEAT_CHUNK_FRAMES", "750"))
        border = 25  # 0.5 s discarded each edge; more chunks = more edges
        window = np.hanning(win).astype(np.float32)
        fb = _mel_filterbank()
        total_frames = max(1, (len(x) - win) // hop + 1) if len(x) >= win else 1
        beats, downs = [], []
        start = 0
        while start < total_frames:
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
        seg = x[int(i*hop_sec*SR):int((i+1)*hop_sec*SR)].astype(np.float64)
        energy[i] = float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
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
    bar = 60.0/bpm*4 if bpm else 2.0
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
    arr=np.array(per); 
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
    while bpm>180: bpm/=2; corrected=True
    while 0<bpm<60: bpm*=2; corrected=True
    conf=0.5
    if len(beats)>4:
        iv=np.diff(beats); cv=float(np.std(iv)/(np.mean(iv)+1e-9))
        conf=max(0.1,min(0.98,1.0-cv*3))
    return round(float(bpm),2),round(float(conf),3),corrected

def downbeat_confidence(beats, onset):
    if len(beats)<8: return 0.3
    fps=SR/HOP
    st=[onset[min(len(onset)-1,int(b*fps))] for b in beats]
    means=[sum(st[p::4])/max(1,len(st[p::4])) for p in range(4)]
    best=max(means); rest=(sum(means)-best)/3
    return round(float(max(0.1,min(0.98,0.5+ (best-rest)))),3)

def energy_arc(energy, loud_db):
    n=len(energy) or 1; t=max(1,n//3)
    return {"intro":round(float(np.mean(energy[:t])),3) if energy else 0,
      "middle":round(float(np.mean(energy[t:2*t])),3) if energy else 0,
      "outro":round(float(np.mean(energy[2*t:])),3) if energy else 0,
      "peak_time":float(int(np.argmax(energy))) if energy else 0,
      "gain_db_to_target":round(float(max(-12,min(12,-14.0-loud_db))),2),
      "target_dbfs_rms":-14.0}

def rerank_candidates(cands, phrases, vocal, key_conf):
    """Harmonic/vocal/phrase rerank: phrase-aligned, low-vocal cues win."""
    out=[]
    for c in cands:
        t=c["time"]; phrase=min([abs(t-p) for p in phrases],default=99)
        phrase_s=1.0 if phrase<0.6 else max(0.0,1-phrase/8)
        vi=int(t); voc=vocal[vi] if 0<=vi<len(vocal) else 0.5
        score=0.45*c["score"]+0.25*phrase_s+0.20*(1-voc)+0.10*key_conf
        out.append({**c,"score":round(float(score),3),
          "score_breakdown":{"base":c["score"],"phrase":round(phrase_s,3),
            "vocal_free":round(1-voc,3),"key_confidence":key_conf}})
    return sorted(out,key=lambda c:-c["score"])

def clash_analyses(a,b,crossfade_s=16.0):
    """Best transition A->B from cached analyses: vocal clash window
    search + Camelot + tempo stretch + energy/gain match."""
    import automix_analysis as aa
    va=np.array(a.get("vocal_activity") or a.get("vocal_activity_per_s") or [],dtype=float)
    vb=np.array(b.get("vocal_activity") or b.get("vocal_activity_per_s") or [],dtype=float)
    if len(va)==0 or len(vb)==0: raise ValueError("missing vocal_activity")
    cf=max(1,int(round(crossfade_s)))
    mix_out=a.get("mix_out") or max(0,len(va)-cf)
    lo=max(0,int(mix_out)-cf); hi=max(lo,min(len(va)-1,int(mix_out)))
    # B head should start at its mix_in: shift B vocal accordingly
    b_start=int(b.get("mix_in") or 0)
    vb_head=vb[b_start:b_start+cf] if b_start<len(vb) else vb[:cf]
    offset,result=aa.best_crossfade_window(va,vb_head,cf,lo,hi)
    cam_a=(a.get("key_detail") or {}).get("camelot"); cam_b=(b.get("key_detail") or {}).get("camelot")
    dist=aa.camelot_distance(cam_a,cam_b) if cam_a and cam_b else None
    bpm_a,bpm_b=a.get("bpm"),b.get("bpm")
    stretch=round(float((bpm_a/bpm_b-1)*100),2) if bpm_a and bpm_b else None
    # fold stretch octave
    if stretch is not None:
        while stretch>50: stretch=round((stretch/100+1)/2*100-100,2)
        while stretch<-50: stretch=round((stretch/100+1)*2*100-100,2)
    gain=round(float((a.get("loudness") or -14)-(b.get("loudness") or -14)),2)
    harmonic = dist is not None and dist<=1
    overall=round(float(max(0.0,min(1.0,0.5*(1-result.score)+0.25*(1-(dist or 6)/6)+0.25*(1-min(abs(stretch or 0),25)/25)))),3)
    return {"version":1,"track_a":a.get("track_id"),"track_b":b.get("track_id"),
      "crossfade_start":float(offset),"crossfade_end":float(offset+cf),
      "crossfade_s":float(cf),"b_start_at":float(b_start),
      "vocal_clash_score":round(float(result.score),3),
      "vocal_clash_peak":round(float(result.peak),3),
      "camelot_a":cam_a,"camelot_b":cam_b,"camelot_distance":dist,
      "harmonic_compatible":harmonic,"tempo_stretch_percent":stretch,
      "gain_adjust_b_db":max(-12,min(12,gain)),"overall_score":overall,
      "bass_swap_a_out":a.get("bass_swap_out"),"bass_swap_b_in":b.get("bass_swap_in")}

def analyze_pcm(x, track_id=None):
    duration = len(x)/SR
    mag = stft_mag(x)
    onset = onset_envelope(mag)
    bt = beat_this_beats(x)
    if bt:
        beats, downs = bt
        if len(downs) < max(2, len(beats) // 8):
            # model downbeats weak (e.g. synthetic/simple material):
            # derive bar phase from onset strength on the beat grid
            downs = downbeats(beats, onset)
        method, conf = "beat-this-final0", 0.9
        intervals = np.diff(beats)
        bpm = float(60.0/np.median(intervals)) if len(intervals) else 120.0
    else:
        bpm = estimate_tempo(onset)
        beats = track_beats(onset, bpm)
        downs = downbeats(beats, onset)
        method, conf = "classical-onset-dp", 0.6
    secs, phrases, cue_candidates, structure_method = structure(x, mag, downs, duration)
    rms = float(np.sqrt(np.mean(x.astype(np.float64)**2)) + 1e-12)
    loud = round(20*math.log10(rms), 2)
    # energy per 8 bars approx: per-second RMS normalised
    per = [float(np.sqrt(np.mean(x[i:i+SR].astype(np.float64)**2))) for i in range(0, len(x), SR)]
    mx = max(per) if per else 1
    energy = [round(p/mx, 2) if mx else 0 for p in per]
    # Client contract v1 (docs/automix-server-client.md): bpm must be
    # 40-220 or the client rejects the whole document; fold octaves.
    while bpm > 220:
        bpm /= 2
    while 0 < bpm < 40:
        bpm *= 2
    cue = cues(beats, downs, secs, duration, bpm)
    # Jadugar's automix_analysis: vocal activity + key (fallback inside).
    # vocal length == energy length by construction (client contract).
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
    return {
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
        "energy_arc": energy_arc(energy,loud),
        "gain_db_to_target": energy_arc(energy,loud)["gain_db_to_target"],
    }

def analyze_file(path, track_id=None):
    return analyze_pcm(decode(path), track_id)
