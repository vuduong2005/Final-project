"""Whether Maria is speaking right now, and how loud her voice is at this moment.

core/tts.py reports when a line starts and ends; the on-screen face (ui/speaking_overlay.py)
reads the loudness to move its mouth in time with the sound.
"""
import math
import sys
import time
import wave
from array import array
from typing import List, Optional, Tuple

FRAME_SECONDS = 1 / 30      # the loudness is measured once per this much sound
MIN_FACE_SECONDS = 0.6      # a mood heard for less than this keeps the face next to it, so the face does not flash

_current = None             # (start time, loudness list, seconds per entry, mood, timeline) while she speaks


def envelope_from_wav(path: str, step: float = FRAME_SECONDS) -> List[float]:
    """Loudness of a 16-bit wav over time: one value from 0 to 1 per `step` seconds.
    Returns an empty list when the file cannot be read (the face then just wobbles)."""
    try:
        with wave.open(path, "rb") as wav:
            if wav.getsampwidth() != 2:
                return []
            rate, channels = wav.getframerate(), wav.getnchannels()
            samples = array("h")
            samples.frombytes(wav.readframes(wav.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        chunk = max(1, int(rate * step)) * channels
        peaks = [max(max(part), -min(part))
                 for part in (samples[i:i + chunk] for i in range(0, len(samples), chunk))]
        loudest = max(peaks, default=0)
        if loudest <= 0:
            return [0.0] * len(peaks)
        # the power lifts the quiet parts a little, so the mouth does not sit closed in soft syllables
        return [min(1.0, peak / loudest) ** 0.6 for peak in peaks]
    except Exception:
        return []


def face_timeline(pieces: List[Tuple[float, float, str]], min_seconds: float = MIN_FACE_SECONDS) -> List[Tuple[float, str]]:
    """When to show which face. `pieces` is [(start, seconds spoken, mood)] in order; the result is
    [(start, mood)], one entry for each change of face. Neighbouring pieces of one mood count together; a mood
    still shorter than `min_seconds` keeps the face before it (the first one takes the face after it)."""
    runs = []                                               # [start, seconds spoken, mood]
    for start, seconds, mood in pieces:
        if runs and runs[-1][2] == mood:
            runs[-1][1] += seconds
        else:
            runs.append([start, seconds, mood])
    if not runs:
        return []
    long_enough = [seconds >= min_seconds for _, seconds, _ in runs]
    if not any(long_enough):                                # all short: the longest one decides the whole line
        return [(runs[0][0], max(runs, key=lambda run: run[1])[2])]
    face = runs[long_enough.index(True)][2]
    timeline = [(runs[0][0], face)]
    for (start, _, mood), keep in zip(runs, long_enough):
        if keep and mood != timeline[-1][1]:
            timeline.append((start, mood))
    return timeline


def begin(envelope: Optional[List[float]] = None, step: float = FRAME_SECONDS, now: Optional[float] = None,
          mood: str = "talk", timeline: Optional[List[Tuple[float, str]]] = None):
    """A line starts playing now. `mood` is "talk" for ordinary lines, "alarm" for danger warnings,
    or one of the faces in ui/maria_sprite.FACES ("sad", "stunned", ...) picked by core/emotion.py.
    `timeline` [(seconds into the line, mood)] changes the face while the line plays; it replaces `mood`."""
    global _current
    _current = (time.monotonic() if now is None else now, envelope or [], step, mood, list(timeline or []))


def end():
    """The line has finished (or failed)."""
    global _current
    _current = None


def mood(now: Optional[float] = None) -> Optional[str]:
    """None while she is silent, otherwise the mood of what she is saying at this moment."""
    current = _current
    if current is None:
        return None
    started, _, _, line_mood, timeline = current
    if not timeline:
        return line_mood
    elapsed = (time.monotonic() if now is None else now) - started
    face = timeline[0][1]
    for start, later in timeline:
        if start > elapsed:
            break
        face = later
    return face


def level(now: Optional[float] = None) -> Optional[float]:
    """None while she is silent, otherwise her loudness right now from 0 to 1."""
    current = _current
    if current is None:
        return None
    started, envelope, step = current[:3]
    elapsed = max(0.0, (time.monotonic() if now is None else now) - started)
    if not envelope:
        return abs(math.sin(elapsed * 9.0))        # loudness unknown: keep the mouth moving anyway
    index = int(elapsed / step)
    return envelope[index] if index < len(envelope) else 0.0
