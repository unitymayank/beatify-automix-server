"""Vocal-activity + key/energy analysis for the Beatify automix server.

Standalone, numpy-only, free/commercial-safe: every heuristic here is
hand-written signal processing and the published Krumhansl-Kessler key
profiles. No model weights, nothing NC-licensed.

Inputs are plain array-likes so the server can feed whatever STFT it
already computes:

- spectrogram: magnitude array shaped (frames, freq_bins)
- freqs: centre frequency (Hz) of each bin, length freq_bins
- frame_seconds: hop duration, for segment timestamps

Main entry points:
    vocal_activity(spectrogram, freqs)      -> per-frame score 0..1
    vocal_segments(scores, frame_seconds)   -> [(start, end, mean), ...]
    chroma_from_spectrogram(spec, freqs)    -> 12-vector (C..B)
    detect_key(chroma)                      -> KeyResult (+ Camelot)
    energy_curve(spectrogram)               -> normalised 0..1 curve
    loudness_db_curve(waveform, frame_len)  -> dBFS per frame
    vocal_clash(scores_a, scores_b, ...)    -> ClashResult
    best_crossfade_window(...)              -> lowest-clash offset
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "KeyResult",
    "ClashResult",
    "vocal_activity",
    "vocal_segments",
    "chroma_from_spectrogram",
    "detect_key",
    "camelot_code",
    "camelot_distance",
    "energy_curve",
    "loudness_db_curve",
    "vocal_clash",
    "best_crossfade_window",
]

VOICE_BAND_HZ = (300.0, 3400.0)
VOICE_CENTRE_HZ = 1000.0
F0_RANGE_HZ = (80.0, 400.0)


def _as_spectrogram(spectrogram, freqs):
    # float32, not float64: a 3-min spectrogram is 30 MB at float32 and
    # the float64 copy + maximum() copy spiked +122 MB (512 MB tier).
    spec = np.asarray(spectrogram, dtype=np.float32)
    freqs = np.asarray(freqs, dtype=np.float32)
    if spec.ndim != 2:
        raise ValueError("spectrogram must be 2-D (frames, freq_bins)")
    if freqs.ndim != 1 or freqs.shape[0] != spec.shape[1]:
        raise ValueError("freqs must be 1-D with one entry per freq bin")
    if not np.isfinite(spec).all():
        spec = np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(freqs).all():
        freqs = np.nan_to_num(freqs, nan=0.0, posinf=0.0, neginf=0.0)
    return (spec if spec.min(initial=0) >= 0 else np.maximum(spec, 0.0)), freqs


def _harmonicity(frame: np.ndarray, freqs: np.ndarray) -> float:
    """Harmonic-comb heuristic: best f0 in voice range explains how much
    of the voice-band energy at its harmonics (1x..6x)."""
    band = (freqs >= VOICE_BAND_HZ[0]) & (freqs <= VOICE_BAND_HZ[1])
    band_energy = float(frame[band].sum())
    if band_energy <= 0:
        return 0.0
    best = 0.0
    # Candidate f0s on a coarse log grid; nearest-bin lookup per harmonic.
    for f0 in np.geomspace(F0_RANGE_HZ[0], F0_RANGE_HZ[1], 40):
        harmonic_energy = 0.0
        for harmonic in range(1, 7):
            target = f0 * harmonic
            if target > VOICE_BAND_HZ[1]:
                break
            idx = int(np.argmin(np.abs(freqs - target)))
            harmonic_energy += float(frame[idx]) / harmonic
        best = max(best, harmonic_energy / band_energy)
    return float(min(best, 1.0))


def vocal_activity(spectrogram, freqs) -> np.ndarray:
    """Per-frame vocal activity score in 0..1.

    Combines three heuristics per frame:
    - voice-band energy ratio (300-3400 Hz share of total energy)
    - spectral centroid proximity to the voice-band centre (~1 kHz)
    - harmonicity (harmonic comb fit for an 80-400 Hz fundamental)
    Silent frames score 0.
    """
    spec, freqs = _as_spectrogram(spectrogram, freqs)
    if spec.shape[0] == 0:
        return np.zeros(0)
    total = spec.sum(axis=1)
    band_mask = (freqs >= VOICE_BAND_HZ[0]) & (freqs <= VOICE_BAND_HZ[1])
    band_ratio = np.divide(
        spec[:, band_mask].sum(axis=1), total, out=np.zeros_like(total), where=total > 0
    )
    centroid = np.divide(
        spec @ freqs, total, out=np.zeros_like(total), where=total > 0
    )
    # Log-distance from voice centre; 0 at centre, ~1 two octaves away.
    with np.errstate(divide="ignore"):
        octaves = np.abs(np.log2(np.maximum(centroid, 1.0) / VOICE_CENTRE_HZ))
    centre_score = np.clip(1.0 - octaves / 2.0, 0.0, 1.0)
    centre_score = np.where(total > 0, centre_score, 0.0)
    harmonicity = np.array([_harmonicity(frame, freqs) for frame in spec])
    score = 0.45 * band_ratio + 0.25 * centre_score + 0.30 * harmonicity
    return np.clip(np.where(total > 0, score, 0.0), 0.0, 1.0)


def _smooth(scores: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or scores.size == 0:
        return scores
    kernel = np.ones(window) / window
    return np.convolve(scores, kernel, mode="same")


def vocal_segments(scores, frame_seconds: float, threshold: float = 0.5,
                   min_seconds: float = 0.3, smooth_window: int = 3):
    """Threshold vocal scores into (start_s, end_s, mean_score) segments
    with hysteresis (enter at threshold, exit at threshold - 0.15)."""
    if isinstance(frame_seconds, bool) or not isinstance(frame_seconds, (int, float)) \
            or not math.isfinite(frame_seconds) or frame_seconds <= 0:
        raise ValueError("frame_seconds must be a positive finite number")
    threshold = max(0.0, min(1.0, float(threshold))) \
        if isinstance(threshold, (int, float)) and math.isfinite(threshold) else 0.5
    raw = np.asarray(scores, dtype=float)
    raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    scores = _smooth(raw, smooth_window)
    segments = []
    start = None
    for i, score in enumerate(scores):
        if start is None and score >= threshold:
            start = i
        elif start is not None and score < threshold - 0.15:
            if (i - start) * frame_seconds >= min_seconds:
                segments.append((start * frame_seconds, i * frame_seconds,
                                 float(scores[start:i].mean())))
            start = None
    if start is not None and (len(scores) - start) * frame_seconds >= min_seconds:
        segments.append((start * frame_seconds, len(scores) * frame_seconds,
                         float(scores[start:].mean())))
    return segments


# Krumhansl-Kessler key profiles (published probe-tone ratings).
_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                      2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                      2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Camelot wheel: major keys are B, minor keys are A.
_CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B",
                  "2B", "9B", "4B", "11B", "6B", "1B"]
_CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A",
                  "11A", "6A", "1A", "8A", "3A", "10A"]


def camelot_code(tonic: int, mode: str) -> str:
    """Camelot code for tonic pitch class 0..11 (C=0) and major/minor."""
    if not 0 <= tonic <= 11:
        raise ValueError("tonic must be a pitch class 0..11")
    if mode == "major":
        return _CAMELOT_MAJOR[tonic]
    if mode == "minor":
        return _CAMELOT_MINOR[tonic]
    raise ValueError("mode must be 'major' or 'minor'")


def camelot_distance(code_a: str, code_b: str) -> int:
    """Wheel distance: 0 same, 1 adjacent/relative, up to 6 opposite."""
    def parse(code):
        if not isinstance(code, str) or len(code) < 2 \
                or code[-1].upper() not in ("A", "B") \
                or not code[:-1].isdigit() \
                or not 1 <= int(code[:-1]) <= 12:
            raise ValueError("invalid Camelot code")
        return int(code[:-1]), code[-1].upper()
    num_a, letter_a = parse(code_a)
    num_b, letter_b = parse(code_b)
    ring = min(abs(num_a - num_b), 12 - abs(num_a - num_b))
    return ring + (0 if letter_a == letter_b else 1) if ring else (0 if letter_a == letter_b else 1)


def chroma_from_spectrogram(spectrogram, freqs, min_hz: float = 50.0,
                            max_hz: float = 5000.0) -> np.ndarray:
    """12-bin chroma (C..B), normalised to sum 1 (zeros if silent)."""
    spec, freqs = _as_spectrogram(spectrogram, freqs)
    chroma = np.zeros(12)
    for magnitude, freq in zip(spec.sum(axis=0), freqs):
        if min_hz <= freq <= max_hz and magnitude > 0:
            midi = 69 + 12 * np.log2(freq / 440.0)
            chroma[int(round(midi)) % 12] += magnitude
    total = chroma.sum()
    return chroma / total if total > 0 else chroma


@dataclass
class KeyResult:
    tonic: int          # pitch class 0..11, C=0
    mode: str           # "major" | "minor"
    name: str           # e.g. "A minor"
    camelot: str        # e.g. "8A"
    confidence: float   # best correlation, -1..1
    margin: float       # best minus second-best correlation


def detect_key(chroma) -> KeyResult:
    """Key detection via chroma correlation with Krumhansl-Kessler
    major/minor profiles over all 12 tonics."""
    chroma = np.asarray(chroma, dtype=float)
    if chroma.shape != (12,):
        raise ValueError("chroma must be a 12-vector")
    if not np.isfinite(chroma).all():
        raise ValueError("chroma must be finite")
    chroma = np.maximum(chroma, 0.0)
    if chroma.sum() <= 0:
        raise ValueError("chroma is silent; cannot detect key")
    results = []
    for mode, profile in (("major", _KK_MAJOR), ("minor", _KK_MINOR)):
        for tonic in range(12):
            rotated = np.roll(profile, tonic)
            corr = float(np.corrcoef(chroma, rotated)[0, 1])
            results.append((corr, tonic, mode))
    results.sort(reverse=True)
    best_corr, tonic, mode = results[0]
    return KeyResult(
        tonic=tonic,
        mode=mode,
        name=f"{_NOTE_NAMES[tonic]} {mode}",
        camelot=camelot_code(tonic, mode),
        confidence=best_corr,
        margin=best_corr - results[1][0],
    )


def energy_curve(spectrogram, smooth_window: int = 5) -> np.ndarray:
    """Normalised per-frame energy 0..1 (peak frame = 1)."""
    spec = np.maximum(np.nan_to_num(
        np.asarray(spectrogram, dtype=np.float32),
        nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    if spec.ndim != 2:
        raise ValueError("spectrogram must be 2-D (frames, freq_bins)")
    energy = np.sqrt((spec ** 2).sum(axis=1))
    energy = _smooth(energy, smooth_window)
    peak = energy.max() if energy.size else 0.0
    return energy / peak if peak > 0 else energy


def loudness_db_curve(waveform, frame_len: int = 2048, hop: int | None = None) -> np.ndarray:
    """Per-frame RMS loudness in dBFS from a mono waveform."""
    wave = np.nan_to_num(np.asarray(waveform, dtype=np.float32),
                           nan=0.0, posinf=0.0, neginf=0.0)
    if wave.ndim != 1:
        raise ValueError("waveform must be 1-D mono")
    hop = hop or frame_len
    if len(wave) < frame_len:
        frames = [wave]
    else:
        frames = [wave[i:i + frame_len]
                  for i in range(0, len(wave) - frame_len + 1, hop)]
    rms = np.array([np.sqrt(np.mean(frame ** 2)) if frame.size else 0.0
                    for frame in frames])
    return 20 * np.log10(np.maximum(rms, 1e-9))


@dataclass
class ClashResult:
    score: float            # 0..1, mean vocal overlap over the overlap
    peak: float             # worst single-frame overlap
    overlap_frames: int
    worst_frame: int        # index into track A of the worst overlap


def vocal_clash(scores_a, scores_b, offset_frames: int = 0) -> ClashResult:
    """Vocal clash if track B starts `offset_frames` into track A
    (negative offset = B starts before A). Overlap per frame is
    min(a, b): both singing at once is what clashes."""
    if isinstance(offset_frames, bool) or not isinstance(offset_frames, (int, np.integer)):
        raise ValueError("offset_frames must be an integer")
    a = np.clip(np.nan_to_num(np.asarray(scores_a, dtype=float),
                nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    b = np.clip(np.nan_to_num(np.asarray(scores_b, dtype=float),
                nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    start_a = max(offset_frames, 0)
    start_b = max(-offset_frames, 0)
    length = min(len(a) - start_a, len(b) - start_b)
    if length <= 0:
        return ClashResult(score=0.0, peak=0.0, overlap_frames=0, worst_frame=-1)
    overlap = np.minimum(a[start_a:start_a + length], b[start_b:start_b + length])
    worst = int(np.argmax(overlap))
    return ClashResult(
        score=float(overlap.mean()),
        peak=float(overlap.max()),
        overlap_frames=int(length),
        worst_frame=start_a + worst,
    )


def best_crossfade_window(scores_a, scores_b, crossfade_frames: int,
                          search_start: int, search_end: int):
    """Offset in [search_start, search_end] minimising vocal clash over a
    crossfade of `crossfade_frames` (B's head over A's tail region).
    Returns (offset, ClashResult).

    Only FULL windows are considered: the whole crossfade must fit in
    both A (at the offset) and B's head. A truncated window would
    understate clash and could pick an offset past A's end.
    """
    for name, value in (("crossfade_frames", crossfade_frames),
                        ("search_start", search_start),
                        ("search_end", search_end)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if crossfade_frames <= 0:
        raise ValueError("crossfade_frames must be positive")
    if search_end < search_start:
        raise ValueError("search_end must be >= search_start")
    a = np.clip(np.nan_to_num(np.asarray(scores_a, dtype=float),
                nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    b = np.clip(np.nan_to_num(np.asarray(scores_b, dtype=float),
                nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if len(b) < crossfade_frames:
        raise ValueError("no full crossfade window fits the given scores")
    last_offset = len(a) - crossfade_frames
    lo = max(0, int(search_start))
    hi = min(int(search_end), last_offset)
    if hi < lo:
        raise ValueError("no full crossfade window fits the given scores")
    head_b = b[:crossfade_frames]
    best_offset, best = None, None
    for offset in range(lo, hi + 1):
        result = vocal_clash(a[offset:offset + crossfade_frames], head_b)
        if best is None or result.score < best.score:
            best_offset, best = offset, result
    return best_offset, best
