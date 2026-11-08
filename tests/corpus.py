"""Synthetic video corpus: 26 categories built from ffmpeg lavfi sources.

Each category declares what the pipeline should find (``Expect``), so one
parametrized suite can prove robustness across very different inputs.
Speech comes from macOS ``say`` (or ``espeak-ng``); categories that need it are
skipped with a clear reason when neither exists.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from video_lens.errors import ExtractionFailed
from video_lens.proc import run_cmd

__all__ = ["CATEGORIES", "SPEECH_TEXT", "VFR_CUTS", "CategorySpec", "CorpusUnavailable",
           "Expect", "build", "ffprobe_json"]

SPEECH_TEXT = (
    "The quick brown fox jumps over the lazy dog. Welcome to the video lens test recording. "
    "Today we will talk about lectures, news reports, and screen recordings. "
    "Every video should be understood, from the first frame to the very last second. "
    "Thank you for listening to this synthetic speech sample."
)
VFR_CUTS = (2.0, 4.0)
_SRT = "1\n00:00:00,500 --> 00:00:02,500\nHello from the subtitle track.\n\n" \
       "2\n00:00:03,000 --> 00:00:05,000\nSecond line of embedded text.\n"
_X264 = ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
_COLORS = ["0x101010", "0xf0f0f0", "0x2020e0", "0xe0e020", "0x20e020", "0xe020e0",
           "0x008080", "0xe08020", "0x602090", "0xa0f0a0", "0x802020", "0x20a0e0"]


class CorpusUnavailable(RuntimeError):
    """A category cannot be built on this machine (missing encoder or speech tool)."""


@dataclass(frozen=True)
class Expect:
    """What the pipeline should find in a category."""

    has_video: bool
    has_audio: bool
    speech: str  # "present" | "none"
    min_frames: int
    max_frames: int
    valid: bool = True


@dataclass(frozen=True)
class CategorySpec:
    """A corpus category: expectations plus build flags."""

    name: str
    expect: Expect
    slow: bool = False
    needs_speech: bool = False


def ffprobe_json(path: Path) -> dict[str, Any] | None:
    """Return ffprobe's JSON for ``path`` or ``None`` if it cannot be read."""
    proc = subprocess.run(  # noqa: S603
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         str(path)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    data: dict[str, Any] = json.loads(proc.stdout)
    return data


def _ff(*args: str | Path) -> None:
    try:
        run_cmd(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
                timeout=180)
    except ExtractionFailed as exc:  # encoder missing or unsupported: skip. Timeouts must fail.
        raise CorpusUnavailable(f"ffmpeg could not build this category: {exc}") from exc


def _speech(out_dir: Path) -> Path:
    """Return a 16 kHz mono wav of ``SPEECH_TEXT`` (built once per corpus dir)."""
    wav = out_dir / "speech.wav"
    if wav.exists():
        return wav
    raw = out_dir / "speech_raw.aiff"
    if shutil.which("say"):
        run_cmd(["say", "-o", str(raw), SPEECH_TEXT], timeout=120)
    elif shutil.which("espeak-ng"):
        raw = out_dir / "speech_raw.wav"
        run_cmd(["espeak-ng", "-w", str(raw), SPEECH_TEXT], timeout=120)
    else:
        raise CorpusUnavailable("no speech synthesizer (need macOS `say` or `espeak-ng`)")
    _ff("-i", raw, "-ar", "16000", "-ac", "1", wav)
    return wav


def _tone(duration: float) -> list[str]:
    expr = f"aevalsrc=0.3*sin(2*PI*440*t)+0.2*sin(2*PI*554*t):s=16000:d={duration}"
    return ["-f", "lavfi", "-i", expr]


def _color(rgb: str, size: str, rate: int, duration: float) -> list[str]:
    return ["-f", "lavfi", "-i", f"color=c={rgb}:s={size}:r={rate}:d={duration}"]


def _concat_colors(n: int, size: str, rate: int, seg: float) -> tuple[list[str], str]:
    """Inputs and a filter graph joining ``n`` solid-color segments of ``seg`` seconds."""
    inputs: list[str] = []
    for i in range(n):
        inputs += _color(_COLORS[i % len(_COLORS)], size, rate, seg)
    labels = "".join(f"[{i}:v]" for i in range(n))
    return inputs, f"{labels}concat=n={n}:v=1:a=0[v]"


def _moving_box(size: str = "320x180", rate: int = 10, duration: float = 6) -> list[str]:
    """A dark scene with a white box swaying side to side (geq evaluates T per frame)."""
    box = "between(X,100+30*sin(T*4),160+30*sin(T*4))*between(Y,110,124)"
    graph = (f"color=c=0x303a4a:s={size}:r={rate}:d={duration},"
             f"geq=lum='if({box},255,lum(X,Y))':cb='cb(X,Y)':cr='cr(X,Y)'")
    return ["-f", "lavfi", "-i", graph]


def _talking_head(out_dir: Path, out: Path) -> Path:
    _ff(*_moving_box(rate=15, duration=30), "-i", _speech(out_dir), "-shortest", *_X264,
        "-c:a", "aac", out)
    return out


def _slides_static(out_dir: Path, out: Path) -> Path:
    inputs, graph = _concat_colors(3, "320x180", 10, 5.0)
    _ff(*inputs, "-i", _speech(out_dir), "-filter_complex", graph, "-map", "[v]", "-map", "3:a",
        "-shortest", *_X264, "-c:a", "aac", out)
    return out


def _screen_recording(out_dir: Path, out: Path) -> Path:
    # drawgrid mimics the dense thin edges of text, the main visual trait of screen recordings.
    # geq (not drawbox: its `t` is thickness, not time) moves a cursor and switches the window.
    cursor = "between(X,20+T*10,28+T*10)*between(Y,100,108)"
    graph = ("color=c=0xf2f2f2:s=320x180:r=10:d=20,drawgrid=w=12:h=14:t=1:c=0x404040@0.7,"
             f"geq=lum='if({cursor},0,if(gt(T,6),43,lum(X,Y)))':cb='cb(X,Y)':cr='cr(X,Y)'")
    _ff("-f", "lavfi", "-i", graph, "-i", _speech(out_dir), "-shortest", *_X264, "-c:a", "aac", out)
    return out


def _fast_cut(_: Path, out: Path) -> Path:
    inputs, graph = _concat_colors(12, "320x180", 10, 0.5)
    _ff(*inputs, *_tone(6), "-filter_complex", graph, "-map", "[v]", "-map", "12:a", "-shortest",
        *_X264, "-c:a", "aac", out)
    return out


def _silent_no_audio(_: Path, out: Path) -> Path:
    inputs, graph = _concat_colors(2, "320x180", 10, 3.0)
    _ff(*inputs, "-filter_complex", graph, "-map", "[v]", "-an", *_X264, out)
    return out


def _silent_track(_: Path, out: Path) -> Path:
    _ff(*_moving_box(duration=4), "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest",
        *_X264, "-c:a", "aac", out)
    return out


def _music_only(_: Path, out: Path) -> Path:
    _ff(*_moving_box(duration=6), *_tone(6), "-shortest", *_X264, "-c:a", "aac", out)
    return out


def _audio_only_m4a(out_dir: Path, out: Path) -> Path:
    _ff("-i", _speech(out_dir), "-c:a", "aac", out)
    return out


def _audio_only_mp3_cover(out_dir: Path, out: Path) -> Path:
    cover = out_dir / "cover.png"
    _ff(*_color("0x2244aa", "64x64", 1, 1), "-frames:v", "1", cover)
    _ff("-i", _speech(out_dir), "-i", cover, "-map", "0", "-map", "1", "-c:a", "libmp3lame",
        "-c:v", "png", "-disposition:v", "attached_pic", "-id3v2_version", "3", out)
    return out


def _rotated_90(out_dir: Path, out: Path) -> Path:
    base = out_dir / "rotated_base.mp4"
    inputs, graph = _concat_colors(2, "320x180", 10, 3.0)
    _ff(*inputs, "-filter_complex", graph, "-map", "[v]", "-an", *_X264, base)
    _ff("-display_rotation", "90", "-i", base, "-c", "copy", out)
    return out


def _portrait(_: Path, out: Path) -> Path:
    box = "between(X,100+T*100,300+T*100)*between(Y,800,1000)"
    graph = ("color=c=0x225522:s=1080x1920:r=5:d=3,"
             f"geq=lum='if({box},255,lum(X,Y))':cb='cb(X,Y)':cr='cr(X,Y)'")
    _ff("-f", "lavfi", "-i", graph, "-an", *_X264, out)
    return out


def _vfr(_: Path, out: Path) -> Path:
    inputs, graph = _concat_colors(3, "320x180", 30, VFR_CUTS[0])
    graph = graph.replace("[v]", ",select='gt(random(0),0.3)'[v]")
    _ff(*inputs, "-filter_complex", graph, "-map", "[v]", "-fps_mode", "vfr", "-an", *_X264, out)
    return out


def _uhd_4k(_: Path, out: Path) -> Path:
    box = "between(X,200+T*300,600+T*300)*between(Y,900,1300)"
    graph = ("color=c=0x112233:s=3840x2160:r=5:d=2,"
             f"geq=lum='if({box},255,lum(X,Y))':cb='cb(X,Y)':cr='cr(X,Y)'")
    _ff("-f", "lavfi", "-i", graph, "-an", *_X264, out)
    return out


def _tiny_1s(_: Path, out: Path) -> Path:
    _ff(*_color("0x884422", "160x90", 10, 1), "-an", *_X264, out)
    return out


def _odd_size(_: Path, out: Path) -> Path:
    _ff(*_color("0x228844", "321x241", 10, 2), "-an", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv444p", out)
    return out


def _yuv444_10bit(_: Path, out: Path) -> Path:
    _ff(*_color("0x884488", "320x180", 10, 2), "-an", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv444p10le", out)
    return out


def _anamorphic(_: Path, out: Path) -> Path:
    _ff(*_color("0x448888", "160x90", 10, 2), "-vf", "setsar=2/1", "-an", *_X264, out)
    return out


def _multi_audio(out_dir: Path, out: Path) -> Path:
    _ff(*_moving_box(duration=30), "-i", _speech(out_dir), *_tone(30), "-map", "0:v", "-map",
        "1:a", "-map", "2:a", "-shortest", *_X264, "-c:a", "aac", out)
    return out


def _embedded_subs(_: Path, out: Path) -> Path:
    srt = out.with_name("embedded_subs_input.txt")
    srt.write_text(_SRT)
    # No -shortest here: with a subtitle input ffmpeg waits forever. Video and tone are both 6 s.
    _ff(*_moving_box(duration=6), *_tone(6), "-i", srt, "-map", "0:v", "-map", "1:a", "-map",
        "2:s", *_X264, "-c:a", "aac", "-c:s", "srt", "-metadata:s:s:0", "language=eng", out)
    return out


def _gif_animated(_: Path, out: Path) -> Path:
    _ff("-f", "lavfi", "-i", "testsrc2=s=64x64:r=5:d=2", out)
    return out


def _sidecar_srt(_: Path, out: Path) -> Path:
    out.with_suffix(".srt").write_text(_SRT)
    _ff(*_moving_box(duration=6), *_tone(6), "-shortest", *_X264, "-c:a", "aac", out)
    return out


def _corrupt_truncated(out_dir: Path, out: Path) -> Path:
    base = out_dir / "corrupt_base.mp4"
    _ff(*_moving_box(duration=6), *_tone(6), "-shortest", *_X264, "-c:a", "aac", base)
    data = base.read_bytes()
    out.write_bytes(data[: max(64, len(data) * 3 // 10)])
    return out


def _not_a_video(_: Path, out: Path) -> Path:
    out.write_text("This is plain text pretending to be a video file.\n" * 20)
    return out


def _long_20min(_: Path, out: Path) -> Path:
    _ff("-f", "lavfi", "-i", "testsrc2=s=160x90:r=2:d=1200",
        "-f", "lavfi", "-i", "sine=frequency=330:duration=1200", "-shortest", *_X264,
        "-c:a", "aac", "-b:a", "24k", out)
    return out


def _wav_no_video(out_dir: Path, out: Path) -> Path:
    shutil.copyfile(_speech(out_dir), out)
    return out


def _start_offset(out_dir: Path, out: Path) -> Path:
    base = out_dir / "offset_base.mp4"
    _ff(*_moving_box(duration=6), *_tone(6), "-shortest", *_X264, "-c:a", "aac", base)
    _ff("-i", base, "-c", "copy", "-output_ts_offset", "5", out)
    return out


def _spec(name: str, hv: bool, ha: bool, speech: str, lo: int, hi: int, *, valid: bool = True,
          slow: bool = False, needs_speech: bool = False) -> tuple[str, CategorySpec]:
    return name, CategorySpec(name, Expect(hv, ha, speech, lo, hi, valid), slow, needs_speech)


CATEGORIES: dict[str, CategorySpec] = dict([
    _spec("talking_head_speech", True, True, "present", 1, 60, needs_speech=True),
    _spec("slides_static", True, True, "present", 3, 40, needs_speech=True),
    _spec("screen_recording", True, True, "present", 2, 80, needs_speech=True),
    _spec("fast_cut", True, True, "none", 8, 120),
    _spec("silent_no_audio_stream", True, False, "none", 2, 60),
    _spec("silent_track", True, True, "none", 1, 60),
    _spec("music_only", True, True, "none", 1, 60),
    _spec("audio_only_m4a", False, True, "present", 0, 0, needs_speech=True),
    _spec("audio_only_mp3_cover", False, True, "present", 0, 0, needs_speech=True),
    _spec("rotated_90", True, False, "none", 2, 60),
    _spec("portrait_1080x1920", True, False, "none", 1, 60),
    _spec("vfr", True, False, "none", 3, 60),
    _spec("uhd_4k", True, False, "none", 1, 60),
    _spec("tiny_1s", True, False, "none", 1, 5),
    _spec("odd_size_321x241", True, False, "none", 1, 60),
    _spec("yuv444_10bit", True, False, "none", 1, 60),
    _spec("anamorphic_sar", True, False, "none", 1, 60),
    _spec("multi_audio", True, True, "present", 1, 60, needs_speech=True),
    _spec("embedded_subs", True, True, "present", 1, 60),
    _spec("gif_animated", True, False, "none", 1, 30),
    _spec("sidecar_srt", True, True, "present", 1, 60),
    _spec("corrupt_truncated", True, True, "none", 0, 0, valid=False),
    _spec("not_a_video", False, False, "none", 0, 0, valid=False),
    _spec("long_20min", True, True, "none", 1, 250, slow=True),
    _spec("wav_no_video", False, True, "present", 0, 0, needs_speech=True),
    _spec("start_offset", True, True, "none", 1, 60),
])

_BUILDERS: dict[str, tuple[str, Callable[[Path, Path], Path]]] = {
    "talking_head_speech": ("mp4", _talking_head), "slides_static": ("mp4", _slides_static),
    "screen_recording": ("mp4", _screen_recording), "fast_cut": ("mp4", _fast_cut),
    "silent_no_audio_stream": ("mp4", _silent_no_audio), "silent_track": ("mp4", _silent_track),
    "music_only": ("mp4", _music_only), "audio_only_m4a": ("m4a", _audio_only_m4a),
    "audio_only_mp3_cover": ("mp3", _audio_only_mp3_cover), "rotated_90": ("mp4", _rotated_90),
    "portrait_1080x1920": ("mp4", _portrait), "vfr": ("mp4", _vfr), "uhd_4k": ("mp4", _uhd_4k),
    "tiny_1s": ("mp4", _tiny_1s), "odd_size_321x241": ("mp4", _odd_size),
    "yuv444_10bit": ("mp4", _yuv444_10bit), "anamorphic_sar": ("mp4", _anamorphic),
    "multi_audio": ("mp4", _multi_audio), "embedded_subs": ("mkv", _embedded_subs),
    "gif_animated": ("gif", _gif_animated), "sidecar_srt": ("mp4", _sidecar_srt),
    "corrupt_truncated": ("mp4", _corrupt_truncated), "not_a_video": ("mp4", _not_a_video),
    "long_20min": ("mp4", _long_20min), "wav_no_video": ("wav", _wav_no_video),
    "start_offset": ("mkv", _start_offset),
}


def build(name: str, out_dir: Path) -> Path:
    """Build one category into ``out_dir`` (reused if already built) and return its path."""
    if name not in _BUILDERS:
        raise KeyError(f"unknown corpus category: {name}")
    ext, builder = _BUILDERS[name]
    target = out_dir / f"{name}.{ext}"
    if target.exists():
        return target
    return builder(out_dir, target)
