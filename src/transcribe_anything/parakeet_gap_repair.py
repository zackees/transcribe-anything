"""Recover speech that FluidAudio's long-form Parakeet decode silently drops.

Parakeet TDT v3 sometimes emits nothing for a whole 11-15 s window of clear
speech, depending on exactly where the window is cut (FluidAudio #909). The
pinned FluidAudio recovers most of these, but a few still slip through on long
files, either as a hole with no words or as one word stretched over the hole
(e.g. "night." lasting 8 s). This pass finds word-less stretches that carry
speech energy, re-transcribes just those stretches with a few different cut
points, and splices the recovered words back in at their absolute times.
"""

from __future__ import annotations

import array
import json
import math
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

GAP_MIN_S = 3.0  # word-less stretches shorter than this are ordinary pauses
WORD_MAX_S = 1.5  # a single word never plausibly covers more than this
SPEECH_DBFS = -40.0  # 100 ms frames louder than this count as speech
SPEECH_FRACTION = 0.3  # a hole is worth repairing if this much of it is speech
REPAIR_PADS_S = (0.5, 1.0, 1.5)  # different cut points; the blank decode is cut-sensitive
MAX_REPAIRS = 200
EDGE_TOLERANCE_S = 0.2  # recovered words may start this much before the hole
DUPLICATE_WINDOW_S = 0.5  # a recovered word matching an existing word this close is the same word re-heard

Transcriber = Callable[[Path], dict[str, Any]]


def find_holes(words: list[dict[str, Any]], duration_s: float) -> list[tuple[float, float]]:
    """Return (start, end) stretches of at least GAP_MIN_S not covered by any word."""
    holes = []
    covered_until = 0.0
    for word in words:
        start = float(word["startTime"])
        if start - covered_until >= GAP_MIN_S:
            holes.append((covered_until, start))
        end = min(float(word["endTime"]), start + WORD_MAX_S)
        covered_until = max(covered_until, end)
    if duration_s - covered_until >= GAP_MIN_S:
        holes.append((covered_until, duration_s))
    return holes


def speech_fraction(wav_path: Path, start_s: float, end_s: float) -> float:
    """Fraction of 100 ms frames in [start_s, end_s) louder than SPEECH_DBFS (16-bit PCM only)."""
    with wave.open(str(wav_path), "rb") as handle:
        if handle.getsampwidth() != 2:
            return 1.0  # unknown format: assume speech so the hole is still retried
        rate, channels = handle.getframerate(), handle.getnchannels()
        first = max(0, int(start_s * rate))
        handle.setpos(min(first, handle.getnframes()))
        samples = array.array("h")
        samples.frombytes(handle.readframes(max(0, int(end_s * rate) - first)))
    if sys.byteorder == "big":
        samples.byteswap()
    step = max(1, rate // 10) * channels
    frames = [samples[i : i + step] for i in range(0, len(samples) - step + 1, step)]
    if not frames:
        return 0.0
    loud = 0
    for frame in frames:
        rms = math.sqrt(sum(s * s for s in frame) / len(frame)) / 32768.0
        if rms > 0 and 20 * math.log10(rms) > SPEECH_DBFS:
            loud += 1
    return loud / len(frames)


def _write_clip(wav_path: Path, start_s: float, end_s: float, out_path: Path) -> None:
    with wave.open(str(wav_path), "rb") as src:
        rate = src.getframerate()
        first = max(0, int(start_s * rate))
        src.setpos(min(first, src.getnframes()))
        data = src.readframes(max(0, int(end_s * rate) - first))
        with wave.open(str(out_path), "wb") as dst:
            dst.setnchannels(src.getnchannels())
            dst.setsampwidth(src.getsampwidth())
            dst.setframerate(rate)
            dst.writeframes(data)


def _recover_hole(wav_path: Path, hole: tuple[float, float], duration_s: float, transcribe: Transcriber, tmp: Path) -> list[dict[str, Any]]:
    start, end = hole
    for pad in REPAIR_PADS_S:
        clip_start, clip_end = max(0.0, start - pad), min(duration_s, end + pad)
        clip = tmp / f"hole_{start:.2f}_{pad}.wav"
        _write_clip(wav_path, clip_start, clip_end, clip)
        raw = transcribe(clip)
        recovered = []
        for word in raw.get("wordTimings", []):
            abs_start = float(word["startTime"]) + clip_start
            if start - EDGE_TOLERANCE_S <= abs_start < end:
                recovered.append({**word, "startTime": abs_start, "endTime": float(word["endTime"]) + clip_start})
        if recovered:
            return recovered
    return []


def _lexical(word: dict[str, Any]) -> str:
    return "".join(ch for ch in str(word.get("word", "")).lower() if ch.isalnum())


def _is_duplicate(candidate: dict[str, Any], words: list[dict[str, Any]]) -> bool:
    """True when an existing word with the same text sits within DUPLICATE_WINDOW_S of the candidate."""
    text, start = _lexical(candidate), float(candidate["startTime"])
    return any(_lexical(w) == text and abs(float(w["startTime"]) - start) <= DUPLICATE_WINDOW_S for w in words)


def repair_dropped_spans(raw: dict[str, Any], wav_path: Path, transcribe: Transcriber) -> dict[str, Any]:
    """Return a copy of FluidAudio's raw result with dropped speech re-transcribed and spliced in."""
    words = [dict(w) for w in raw.get("wordTimings", []) if str(w.get("word", "")).strip()]
    duration_s = float(raw.get("durationSeconds", 0.0))
    holes = [h for h in find_holes(words, duration_s) if speech_fraction(wav_path, *h) >= SPEECH_FRACTION]
    repairs = []
    with tempfile.TemporaryDirectory(prefix="transcribe-anything-gap-") as tmp:
        for hole in holes[:MAX_REPAIRS]:
            recovered = [word for word in _recover_hole(wav_path, hole, duration_s, transcribe, Path(tmp)) if not _is_duplicate(word, words)]
            repairs.append({"start": round(hole[0], 3), "end": round(hole[1], 3), "recovered_words": len(recovered)})
            if not recovered:
                continue
            first_new = recovered[0]["startTime"]
            for word in words:  # a word stretched over the hole ends where the recovered speech starts
                if float(word["startTime"]) < first_new < float(word["endTime"]):
                    word["endTime"] = max(float(word["startTime"]), first_new)
            words.extend(recovered)
    if not repairs:
        return raw
    words.sort(key=lambda w: float(w["startTime"]))
    repaired = dict(raw)
    repaired["wordTimings"] = words
    if any(r["recovered_words"] for r in repairs):
        repaired["text"] = " ".join(str(w["word"]).strip() for w in words)
    repaired["gapRepairs"] = repairs
    return repaired


def fluidaudio_transcriber(binary: Path, version: str) -> Transcriber:
    """Transcribe a short clip with the same FluidAudio settings as the main pass."""

    def transcribe(clip: Path) -> dict[str, Any]:
        out = clip.with_suffix(".json")
        command = [str(binary), "transcribe", str(clip), "--model-version", version, "--encoder-precision", "int8", "--metadata", "--word-timestamps", "--output-json", str(out)]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode or not out.exists():
            return {}
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    return transcribe
