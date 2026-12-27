"""Synthetic-input tests: python3 -m unittest test_automix_analysis -v"""

import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from automix_analysis import (
    best_crossfade_window,
    camelot_code,
    camelot_distance,
    chroma_from_spectrogram,
    detect_key,
    energy_curve,
    loudness_db_curve,
    vocal_activity,
    vocal_clash,
    vocal_segments,
)

FREQS = np.geomspace(50, 16000, 128)


def frame_with_peaks(peaks):
    """Magnitude frame with gaussian peaks at {hz: magnitude}."""
    frame = np.full(len(FREQS), 0.01)
    for hz, magnitude in peaks.items():
        frame += magnitude * np.exp(-0.5 * (np.log2(FREQS / hz) / 0.05) ** 2)
    return frame


def vocal_frame(f0=200.0):
    return frame_with_peaks({f0 * h: 1.0 / h for h in range(1, 9)})


def bass_frame():
    return frame_with_peaks({55: 2.0, 110: 1.0})


class VocalActivityTest(unittest.TestCase):
    def test_vocal_scores_higher_than_bass_and_silence(self):
        spec = np.stack([vocal_frame(), bass_frame(), np.zeros(len(FREQS))])
        scores = vocal_activity(spec, FREQS)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], 0.5)
        self.assertEqual(scores[2], 0.0)

    def test_segments_with_hysteresis(self):
        scores = np.array([0.1] * 5 + [0.9] * 10 + [0.1] * 5)
        segments = vocal_segments(scores, frame_seconds=0.1, smooth_window=1)
        self.assertEqual(len(segments), 1)
        start, end, mean = segments[0]
        self.assertAlmostEqual(start, 0.5)
        self.assertAlmostEqual(end, 1.5)
        self.assertGreater(mean, 0.8)


class KeyTest(unittest.TestCase):
    def test_c_major_and_a_minor(self):
        c_major = np.zeros(12)
        c_major[[0, 4, 7]] = [3, 2, 2]  # C E G
        result = detect_key(c_major)
        self.assertEqual((result.name, result.camelot), ("C major", "8B"))

        a_minor = np.zeros(12)
        a_minor[[9, 0, 4]] = [3, 2, 2]  # A C E
        result = detect_key(a_minor)
        self.assertEqual((result.name, result.camelot), ("A minor", "8A"))
        self.assertGreater(result.margin, 0)

    def test_chroma_from_spectrogram(self):
        # A4 (440) + C5 + E5 peaks -> A minor chroma.
        spec = np.stack([frame_with_peaks({440: 3, 523.25: 2, 659.25: 2})])
        chroma = chroma_from_spectrogram(spec, FREQS)
        self.assertAlmostEqual(chroma.sum(), 1.0)
        self.assertEqual(detect_key(chroma).name, "A minor")

    def test_camelot(self):
        self.assertEqual(camelot_code(9, "minor"), "8A")
        self.assertEqual(camelot_distance("8A", "8A"), 0)
        self.assertEqual(camelot_distance("8A", "8B"), 1)   # relative major
        self.assertEqual(camelot_distance("8A", "9A"), 1)   # adjacent
        self.assertEqual(camelot_distance("8A", "2A"), 6)   # opposite


class EnergyTest(unittest.TestCase):
    def test_energy_curve_normalised(self):
        spec = np.stack([bass_frame() * 0.1, bass_frame(), bass_frame() * 0.5])
        curve = energy_curve(spec, smooth_window=1)
        self.assertAlmostEqual(curve.max(), 1.0)
        self.assertLess(curve[0], curve[2])

    def test_loudness_db(self):
        quiet = np.full(4096, 0.01)
        loud = np.full(4096, 0.5)
        self.assertLess(loudness_db_curve(quiet)[0], loudness_db_curve(loud)[0])
        self.assertAlmostEqual(loudness_db_curve(loud)[0], -6.02, places=1)


class ClashTest(unittest.TestCase):
    def test_clash_scoring(self):
        singing = np.ones(20)
        silent = np.zeros(20)
        self.assertEqual(vocal_clash(singing, silent).score, 0.0)
        self.assertEqual(vocal_clash(singing, singing).score, 1.0)
        # B starts after A ends: no overlap.
        self.assertEqual(vocal_clash(singing, singing, offset_frames=20).overlap_frames, 0)

    def test_best_crossfade_avoids_vocals(self):
        a = np.array([0.9] * 10 + [0.0] * 10)   # vocals end halfway
        b = np.array([0.9] * 20)                # B sings from the start
        offset, result = best_crossfade_window(a, b, crossfade_frames=5,
                                               search_start=0, search_end=15)
        self.assertGreaterEqual(offset, 10)
        self.assertEqual(result.score, 0.0)


if __name__ == "__main__":
    unittest.main()
