"""Song structure analysis for the Beatify automix server.

Classical novelty segmentation only — no learned weights, nothing
non-commercial. numpy is the only dependency.

Input is per-frame features from the caller's audio pipeline:
energy, novelty and chroma per frame, plus downbeat times in
seconds. Output is plain data: section boundaries with heuristic
labels (intro/verse/chorus/bridge/outro), phrase boundaries every
8/16 bars from the downbeats, and mix-in/mix-out cue candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass
class Section:
    start: float
    end: float
    label: str
    confidence: float
    mean_energy: float


@dataclass
class PhraseBoundary:
    time: float
    bars_from_start: int
    strength: float  # 1.0 for 16-bar, 0.6 for 8-bar


@dataclass
class CueCandidate:
    time: float
    kind: str  # "mix_in" or "mix_out"
    confidence: float
    reason: str


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=float),
                             nan=0.0, posinf=0.0, neginf=0.0)
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def _peak_pick(curve: np.ndarray, min_distance: int, threshold: float) -> list[int]:
    peaks: list[int] = []
    order = np.argsort(curve)[::-1]
    taken = np.zeros(len(curve), dtype=bool)
    for index in order:
        if curve[index] < threshold:
            break
        if taken[index]:
            continue
        # Must be a local maximum in a small neighbourhood.
        lo = max(0, index - 2)
        hi = min(len(curve), index + 3)
        if curve[index] < curve[lo:hi].max():
            continue
        peaks.append(int(index))
        lo = max(0, index - min_distance)
        hi = min(len(curve), index + min_distance + 1)
        taken[lo:hi] = True
    return sorted(peaks)


def _snap_to_downbeat(time: float, downbeats: np.ndarray, tolerance: float) -> float:
    if len(downbeats) == 0:
        return time
    nearest = downbeats[np.argmin(np.abs(downbeats - time))]
    return float(nearest) if abs(nearest - time) <= tolerance else time


def _segment_features(
    energy: np.ndarray, chroma: np.ndarray, bounds_frames: list[int]
) -> list[tuple[float, np.ndarray]]:
    features = []
    for start, end in zip(bounds_frames, bounds_frames[1:]):
        segment_energy = float(energy[start:end].mean()) if end > start else 0.0
        segment_chroma = (
            chroma[start:end].mean(axis=0) if end > start else np.zeros(chroma.shape[1])
        )
        features.append((segment_energy, segment_chroma))
    return features


def _label_sections(features: list[tuple[float, np.ndarray]]) -> list[str]:
    count = len(features)
    if count == 0:
        return []
    energies = np.array([energy for energy, _ in features])
    span = energies.max() - energies.min()
    norm_energy = (energies - energies.min()) / span if span > 0 else np.zeros(count)
    # Repetition: best chroma cosine similarity to any other segment.
    repetition = np.zeros(count)
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            a, b = features[i][1], features[j][1]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            if denom > 0:
                repetition[i] = max(repetition[i], float(a @ b / denom))
    labels = ["verse"] * count
    for i in range(count):
        if norm_energy[i] >= 0.7 and repetition[i] >= 0.8:
            labels[i] = "chorus"
    if count >= 3 and labels[0] != "chorus" and norm_energy[0] <= 0.5:
        labels[0] = "intro"
    if count >= 3 and labels[-1] != "chorus" and norm_energy[-1] <= 0.5:
        labels[-1] = "outro"
    # One bridge: the least repetitive non-chorus middle section.
    middle = [
        i
        for i in range(count)
        if labels[i] == "verse" and count // 3 <= i < max(count // 3 + 1, 2 * count // 3 + 1)
    ]
    if count >= 5 and middle:
        bridge = min(middle, key=lambda i: repetition[i])
        if repetition[bridge] < 0.9:
            labels[bridge] = "bridge"
    return labels


def analyze_structure(
    energy,
    novelty,
    chroma,
    downbeats,
    frame_hop_sec: float = 0.5,
    min_section_sec: float = 8.0,
) -> dict:
    """Analyse one track's structure from per-frame features.

    energy/novelty: 1-D arrays, one value per frame.
    chroma: (frames, 12) or (12, frames).
    downbeats: bar start times in seconds (may be empty).
    Returns {"sections", "boundaries", "phrases", "cues"} as plain
    dicts/lists ready to serialise.
    """
    if isinstance(frame_hop_sec, bool) \
            or not isinstance(frame_hop_sec, (int, float)) \
            or not math.isfinite(frame_hop_sec) or frame_hop_sec <= 0:
        raise ValueError("frame_hop_sec must be a positive finite number")
    if isinstance(min_section_sec, bool) \
            or not isinstance(min_section_sec, (int, float)) \
            or not math.isfinite(min_section_sec) or min_section_sec <= 0:
        min_section_sec = 8.0
    energy = np.nan_to_num(np.asarray(energy, dtype=float).ravel(),
                             nan=0.0, posinf=0.0, neginf=0.0)
    novelty = np.nan_to_num(np.asarray(novelty, dtype=float).ravel(),
                              nan=0.0, posinf=0.0, neginf=0.0)
    chroma = np.nan_to_num(np.asarray(chroma, dtype=float),
                             nan=0.0, posinf=0.0, neginf=0.0)
    downbeats = np.asarray(
        sorted({float(d) for d in downbeats
                if isinstance(d, (int, float)) and not isinstance(d, bool)
                and math.isfinite(d) and d >= 0}), dtype=float)
    frames = min(len(energy), len(novelty))
    if frames == 0:
        return {"sections": [], "boundaries": [], "phrases": [], "cues": []}
    energy, novelty = energy[:frames], novelty[:frames]
    if chroma.ndim != 2:
        chroma = np.zeros((frames, 12))
    elif chroma.shape[0] == 12 and chroma.shape[1] == frames and frames != 12:
        chroma = chroma.T
    if chroma.shape[0] < frames:
        chroma = np.pad(chroma, ((0, frames - chroma.shape[0]), (0, 0)))
    chroma = chroma[:frames]
    duration = frames * frame_hop_sec

    # Novelty curve: supplied novelty plus chroma/energy change, so a
    # boundary still shows when one feature is flat.
    chroma_change = np.zeros(frames)
    if frames > 1:
        chroma_change[1:] = np.linalg.norm(np.diff(chroma, axis=0), axis=1)
    energy_change = np.zeros(frames)
    if frames > 1:
        energy_change[1:] = np.abs(np.diff(energy))

    def normalise(values: np.ndarray) -> np.ndarray:
        peak = values.max()
        return values / peak if peak > 0 else values

    curve = (
        normalise(_smooth(novelty, 3))
        + 0.5 * normalise(_smooth(chroma_change, 3))
        + 0.5 * normalise(_smooth(energy_change, 3))
    )
    min_distance = max(1, int(round(min_section_sec / frame_hop_sec)))
    threshold = float(curve.mean() + curve.std())
    peaks = _peak_pick(curve, min_distance, threshold) if curve.max() > 0 else []
    # Keep peaks away from the very start/end; those are not sections.
    peaks = [p for p in peaks if min_distance // 2 <= p <= frames - min_distance // 2]

    bounds_frames = [0, *peaks, frames]
    features = _segment_features(energy, chroma, bounds_frames)
    labels = _label_sections(features)
    sections: list[Section] = []
    for i, (start_frame, end_frame) in enumerate(zip(bounds_frames, bounds_frames[1:])):
        start = _snap_to_downbeat(start_frame * frame_hop_sec, downbeats, 1.0)
        end = _snap_to_downbeat(end_frame * frame_hop_sec, downbeats, 1.0)
        if i == 0:
            start = 0.0
        if i == len(labels) - 1:
            end = duration
        peak_strength = (
            float(curve[start_frame]) if 0 < start_frame < frames else 1.0
        )
        sections.append(
            Section(
                start=round(start, 3),
                end=round(end, 3),
                label=labels[i],
                confidence=round(min(1.0, peak_strength), 3),
                mean_energy=round(features[i][0], 4),
            )
        )
    boundaries = [section.start for section in sections[1:]]

    phrases: list[PhraseBoundary] = []
    for bar, time in enumerate(downbeats):
        if bar == 0:
            continue
        if bar % 16 == 0:
            phrases.append(PhraseBoundary(round(float(time), 3), bar, 1.0))
        elif bar % 8 == 0:
            phrases.append(PhraseBoundary(round(float(time), 3), bar, 0.6))

    cues: list[CueCandidate] = []
    for section in sections:
        if section.label == "intro":
            cues.append(
                CueCandidate(section.end, "mix_in", 0.9, "intro ends, first full section")
            )
        if section.label == "outro":
            cues.append(
                CueCandidate(section.start, "mix_out", 0.9, "outro starts")
            )
    for phrase in phrases:
        if phrase.time <= duration / 3:
            cues.append(
                CueCandidate(
                    phrase.time,
                    "mix_in",
                    0.5 + 0.3 * phrase.strength,
                    f"{phrase.bars_from_start}-bar phrase boundary",
                )
            )
        if phrase.time >= 2 * duration / 3:
            cues.append(
                CueCandidate(
                    phrase.time,
                    "mix_out",
                    0.5 + 0.3 * phrase.strength,
                    f"{phrase.bars_from_start}-bar phrase boundary",
                )
            )
    # Dedupe near-identical cues, keeping the most confident.
    cues.sort(key=lambda cue: -cue.confidence)
    kept: list[CueCandidate] = []
    for cue in cues:
        if any(
            other.kind == cue.kind and abs(other.time - cue.time) < 1.0
            for other in kept
        ):
            continue
        kept.append(cue)
    kept.sort(key=lambda cue: (cue.time, cue.kind))

    return {
        "sections": [asdict(section) for section in sections],
        "boundaries": boundaries,
        "phrases": [asdict(phrase) for phrase in phrases],
        "cues": [asdict(cue) for cue in kept],
    }
