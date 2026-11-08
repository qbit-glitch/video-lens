"""Audio extraction, speech detection, and chunking for the recognition backends."""
from __future__ import annotations

import logging
import wave
from pathlib import Path

import numpy as np

from video_lens.config import Settings
from video_lens.errors import ExtractionFailed
from video_lens.proc import find_tool, run_cmd

__all__ = ["extract_audio", "read_wav_samples", "speech_activity", "split_wav"]

logger = logging.getLogger(__name__)

_RATE = 16000
_FRAME_SECONDS = 0.025
_ACTIVE_RMS = 0.01  # about -40 dBFS: quieter frames count as silence
_MIN_MODULATION = 0.3  # speech energy varies a lot; steady tones and noise do not
_READ_SECONDS = 30


def extract_audio(video: Path, out: Path, win: tuple[float, float],
                  settings: Settings) -> Path | None:
    """Write the window's first audio track as 16 kHz mono wav, or ``None`` if there is none."""
    start, end = win
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video), "-t", f"{end - start:.3f}", "-map", "0:a:0", "-vn", "-ac", "1",
            "-ar", str(_RATE), "-c:a", "pcm_s16le", str(out)]
    try:
        run_cmd(cmd, timeout=max(float(settings.tool_timeout_s), (end - start) / 10))
    except ExtractionFailed as exc:
        logger.info("no audio extracted from %s: %s", video.name, exc)
        return None
    return out if out.exists() and out.stat().st_size > 44 else None


def speech_activity(audio: Path, settings: Settings) -> float:
    """Fraction of the audio that is plausibly speech, 0 for silence, tones, and steady noise.

    A frame is *active* if it is louder than the silence floor. Active audio only counts when
    its loudness fluctuates the way speech does; a steady tone or hiss has almost constant
    energy and scores 0. (Music can still pass; the recognizer's own filters handle that.)
    """
    del settings  # reserved for future tuning; the gate is deterministic
    frame_len = int(_RATE * _FRAME_SECONDS)
    energies: list[np.ndarray] = []
    try:
        with wave.open(str(audio), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                return 0.0
            while raw := wav.readframes(wav.getframerate() * _READ_SECONDS):
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                usable = len(samples) // frame_len * frame_len
                if usable:
                    frames = samples[:usable].reshape(-1, frame_len)
                    energies.append(np.sqrt(np.mean(frames**2, axis=1)))
    except (wave.Error, EOFError, OSError):
        return 0.0
    if not energies:
        return 0.0
    rms = np.concatenate(energies)
    active = rms > _ACTIVE_RMS
    if not active.any():
        return 0.0
    loud = rms[active]
    modulation = float(loud.std() / loud.mean())
    return float(active.mean()) if modulation >= _MIN_MODULATION else 0.0


def read_wav_samples(audio: Path) -> np.ndarray:
    """Load a 16-bit mono wav as float32 samples in -1..1 (what recognizers want)."""
    with wave.open(str(audio), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def split_wav(audio: Path, chunk_seconds: float, outdir: Path) -> list[tuple[float, Path]]:
    """Cut a wav into chunks of ``chunk_seconds``; returns ``(offset_seconds, path)`` pairs."""
    with wave.open(str(audio), "rb") as wav:
        rate, total = wav.getframerate(), wav.getnframes()
        per_chunk = int(chunk_seconds * rate)
        if total <= per_chunk:
            return [(0.0, audio)]
        outdir.mkdir(parents=True, exist_ok=True)
        params = wav.getparams()
        chunks: list[tuple[float, Path]] = []
        for index, first in enumerate(range(0, total, per_chunk)):
            path = outdir / f"chunk_{index:04d}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams(params)
                out.writeframes(wav.readframes(min(per_chunk, total - first)))
            chunks.append((first / rate, path))
    return chunks
