"""Synthetic tests: a built intro-verse-chorus-bridge-chorus-outro
pattern must come back with boundaries and labels in the right places.
Run: python3 -m pytest test_song_structure.py  (or plain python3)."""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from song_structure import analyze_structure

HOP = 0.5
# (seconds, energy, chroma centre) per built section.
PLAN = [
    (16, 0.2, 0),    # intro
    (32, 0.55, 2),   # verse
    (32, 0.95, 5),   # chorus
    (16, 0.45, 9),   # bridge
    (32, 0.95, 5),   # chorus again (same chroma as first chorus)
    (16, 0.15, 0),   # outro
]


def synthetic():
    rng = np.random.default_rng(7)
    energy, chroma, novelty = [], [], []
    boundary_times = []
    elapsed = 0.0
    for seconds, level, centre in PLAN:
        frames = int(seconds / HOP)
        if elapsed > 0:
            boundary_times.append(elapsed)
        for i in range(frames):
            energy.append(level + rng.normal(0, 0.02))
            vec = np.full(12, 0.05)
            vec[centre] = 1.0
            vec[(centre + 4) % 12] = 0.6
            chroma.append(vec + rng.normal(0, 0.01, 12))
            novelty.append(0.05)
        novelty[-frames] = 1.0  # spike at the section start
        elapsed += seconds
    downbeats = np.arange(0, elapsed, 2.0)  # a bar every 2 seconds
    return (
        np.array(energy),
        np.array(novelty),
        np.array(chroma),
        downbeats,
        boundary_times,
        elapsed,
    )


def test_boundaries_and_labels():
    energy, novelty, chroma, downbeats, expected, duration = synthetic()
    result = analyze_structure(energy, novelty, chroma, downbeats, frame_hop_sec=HOP)
    sections = result["sections"]
    assert sections[0]["start"] == 0.0
    assert abs(sections[-1]["end"] - duration) < 0.01
    found = result["boundaries"]
    for want in expected:
        assert any(abs(got - want) <= 2.0 for got in found), (want, found)
    labels = [s["label"] for s in sections]
    assert labels[0] == "intro", labels
    assert labels[-1] == "outro", labels
    assert labels.count("chorus") >= 2, labels
    assert "verse" in labels, labels


def test_phrases_and_cues():
    energy, novelty, chroma, downbeats, _, _ = synthetic()
    result = analyze_structure(energy, novelty, chroma, downbeats, frame_hop_sec=HOP)
    phrases = result["phrases"]
    assert phrases, "expected phrase boundaries"
    assert all(p["bars_from_start"] % 8 == 0 for p in phrases)
    assert any(p["strength"] == 1.0 for p in phrases)
    kinds = {cue["kind"] for cue in result["cues"]}
    assert kinds == {"mix_in", "mix_out"}
    mix_in = [c for c in result["cues"] if c["kind"] == "mix_in"]
    assert any(abs(c["time"] - 16.0) <= 2.0 for c in mix_in)


def test_empty_and_flat_inputs():
    empty = analyze_structure([], [], np.zeros((0, 12)), [])
    assert empty == {"sections": [], "boundaries": [], "phrases": [], "cues": []}
    flat = analyze_structure(
        np.full(100, 0.5), np.zeros(100), np.zeros((100, 12)), [], frame_hop_sec=HOP
    )
    assert len(flat["sections"]) == 1
    assert flat["phrases"] == []


if __name__ == "__main__":
    test_boundaries_and_labels()
    test_phrases_and_cues()
    test_empty_and_flat_inputs()
    print("3 tests passed")
