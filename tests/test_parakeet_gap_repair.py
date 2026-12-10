"""Tests for re-transcribing speech that the long-form Parakeet decode dropped."""

from __future__ import annotations

import math
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from transcribe_anything.parakeet_gap_repair import (
    find_holes,
    repair_dropped_spans,
    speech_fraction,
)

RATE = 16000


def _word(text: str, start: float, end: float) -> dict:
    return {"word": text, "startTime": start, "endTime": end, "confidence": 0.9}


def _write_wav(path: Path, loud_spans: list[tuple[float, float]], duration_s: float) -> None:
    """Silence with a speech-level tone inside each loud span."""
    frames = bytearray()
    for i in range(int(duration_s * RATE)):
        t = i / RATE
        loud = any(a <= t < b for a, b in loud_spans)
        value = int(8000 * math.sin(2 * math.pi * 220 * t)) if loud else 0
        frames += value.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(bytes(frames))


class FindHolesTest(unittest.TestCase):
    def test_ordinary_pauses_are_not_holes(self) -> None:
        words = [_word("a", 0.0, 0.5), _word("b", 2.0, 2.4), _word("c", 4.5, 5.0)]
        self.assertEqual(find_holes(words, 6.0), [])

    def test_finds_middle_and_tail_holes(self) -> None:
        words = [_word("a", 0.0, 0.5), _word("b", 5.0, 5.5)]
        self.assertEqual(find_holes(words, 12.0), [(0.5, 5.0), (5.5, 12.0)])

    def test_a_stretched_word_does_not_hide_a_hole(self) -> None:
        words = [_word("night.", 10.0, 18.0), _word("and", 18.0, 18.3)]
        self.assertEqual(find_holes(words, 18.3), [(0.0, 10.0), (11.5, 18.0)])


class RepairTest(unittest.TestCase):
    def test_speech_fraction_separates_silence_from_speech(self) -> None:
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            _write_wav(wav, [(2.0, 4.0)], 6.0)
            self.assertEqual(speech_fraction(wav, 0.0, 2.0), 0.0)
            self.assertGreater(speech_fraction(wav, 2.0, 4.0), 0.9)

    def test_splices_recovered_words_at_absolute_times(self) -> None:
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            _write_wav(wav, [(0.0, 12.0)], 12.0)
            raw = {
                "durationSeconds": 12.0,
                "text": "night. and",
                "wordTimings": [_word("night.", 1.0, 9.0), _word("and", 9.0, 9.3)],
            }
            calls = []

            def transcribe(clip: Path) -> dict:
                calls.append(clip)
                with wave.open(str(clip), "rb") as handle:
                    clip_len = handle.getnframes() / RATE
                # The hole is 2.5-9.0 s (it starts at 1.0 + WORD_MAX_S) and the clip starts 0.5 s earlier, at 2.0 s.
                # "It" and "was" land at 2.8 and 3.0 s; "and" re-heard at 8.8 s duplicates the existing "and" at 9.0 s.
                return {
                    "wordTimings": [_word("It", 0.8, 1.0), _word("was", 1.0, 1.2), _word("and", 6.8, 7.0)],
                    "durationSeconds": clip_len,
                }

            repaired = repair_dropped_spans(raw, wav, transcribe)

        self.assertEqual([w["word"] for w in repaired["wordTimings"]], ["night.", "It", "was", "and"])
        self.assertAlmostEqual(repaired["wordTimings"][1]["startTime"], 2.8)
        self.assertAlmostEqual(repaired["wordTimings"][0]["endTime"], 2.8)
        self.assertEqual(repaired["text"], "night. It was and")
        self.assertEqual(repaired["gapRepairs"][0]["recovered_words"], 2)

    def test_silent_holes_are_left_alone(self) -> None:
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            _write_wav(wav, [(0.0, 1.0)], 10.0)
            raw = {"durationSeconds": 10.0, "text": "hi", "wordTimings": [_word("hi", 0.2, 0.6)]}
            repaired = repair_dropped_spans(raw, wav, lambda clip: self.fail("silence should not be re-transcribed"))
        self.assertIs(repaired, raw)


if __name__ == "__main__":
    unittest.main()
