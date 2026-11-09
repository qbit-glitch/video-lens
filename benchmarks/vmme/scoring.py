"""The Video-MME multiple-choice prompt and strict answer extraction.

The wording follows the official evaluation in lmms-eval's Video-MME task
(https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/videomme/utils.py,
retrieved 2026-11-08): an instruction, the question, one option per line, then
"The best answer is:". The subtitle variant of the instruction says "the video and the
subtitles"; every arm here uses the no-subtitle instruction so prompts are identical.

Extraction is deliberately strict: a reply counts only when it clearly names one option.
Anything hedged, negated, or listing several options is invalid (and scored wrong).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from benchmarks.vmme.data import Question

__all__ = ["EXAMINE_FIRST", "FRAME_PREAMBLE", "PROMPT_INSTRUCTION", "PROMPT_SUFFIX",
           "SPEECH_PREAMBLE", "VARIANTS", "VIDEO_LENS_PREAMBLE", "VIDEO_LENS_PREAMBLE_EVIDENCE",
           "Outcome", "build_prompt", "extract_letter",
           "option_letters", "prompt_hash", "score"]

PROMPT_INSTRUCTION = ("Select the best answer to the following multiple-choice question based on "
                      "the video. Respond with only the letter (A, B, C, or D) of the correct "
                      "option.")
PROMPT_SUFFIX = "The best answer is:"

# Arm-specific wording. It is part of the prompt hash, so editing it after the freeze is refused.
EXAMINE_FIRST = ("Do not answer from the question alone: examine the video material first, "
                 "then answer.")
FRAME_PREAMBLE = ("A video of {duration:.0f} seconds has been sampled into {k} evenly spaced "
                  "frames, in time order (the number in each file name is the time in seconds). "
                  "View them with the Read tool:\n{files}")
SPEECH_PREAMBLE = "\nThe video's speech transcript is in {transcript}; read it too."
VIDEO_LENS_PREAMBLE = ("Use the video-lens tools to watch the video at {video} (it is "
                       "{duration:.0f} seconds long). Start with video_watch, and look closer "
                       "with video_segment or video_frames when the question needs detail.")
# The video_lens arm can be run with a second wording that points at video_evidence (the
# retrieval tool). "watch" is the original and stays the default, so experiments frozen
# before this variant existed still verify.
VIDEO_LENS_PREAMBLE_EVIDENCE = (
    "Use the video-lens tools to watch the video at {video} (it is {duration:.0f} seconds "
    "long). Start with video_watch to get its video_id. Then call video_evidence with the "
    "video_id, the question and the answer options to find the moments that matter, and look "
    "at the frames it returns before you answer. Use video_segment or video_frames if you "
    "need more detail.")
VARIANTS: tuple[str, ...] = ("watch", "evidence")


def option_letters(count: int) -> str:
    """The option letters for ``count`` options: ``"ABCD"`` for 4, ``"ABCDE"`` for 5."""
    if not 2 <= count <= 10:
        raise ValueError(f"a question needs 2 to 10 options, not {count}")
    return "ABCDEFGHIJ"[:count]


def _instruction(count: int) -> str:
    """The instruction naming this question's letters; byte-identical to the original for 4."""
    letters = option_letters(count)
    spoken = " or ".join(letters) if count == 2 else ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return PROMPT_INSTRUCTION.replace("(A, B, C, or D)", f"({spoken})")


def build_prompt(q: Question) -> str:
    """The standard prompt: instruction, question, options, answer cue."""
    return "\n".join([_instruction(len(q.options)), q.question, *q.options, PROMPT_SUFFIX])


def prompt_hash(variant: str = "watch") -> str:
    """sha256 of the instruction and the prompt layout (recorded in the freeze record).

    The ``evidence`` variant also covers its own preamble; ``watch`` hashes exactly what it
    always did.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown video_lens prompt variant {variant!r}; use one of {VARIANTS}")
    parts = [PROMPT_INSTRUCTION, "{question}", "{options}", PROMPT_SUFFIX, EXAMINE_FIRST,
             FRAME_PREAMBLE, SPEECH_PREAMBLE, VIDEO_LENS_PREAMBLE]
    if variant == "evidence":
        parts.append(VIDEO_LENS_PREAMBLE_EVIDENCE)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


Patterns = tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]]


def _forms(letters: str) -> Patterns:
    cls = f"[{letters}{letters.lower()}]"
    whole = re.compile(rf"\(?\s*({cls})\s*\)?\s*[.!]?")
    echo = re.compile(rf"\(?({letters.join(['[', ']'])})[.)]\s+\S")
    # Only the lead-in words are case-insensitive; the letter itself must be uppercase here,
    # because a lowercase "a" after "answer is" is usually the English article.
    phrase = re.compile(
        rf"(?i:(?:the\s+)?(?:best\s+|correct\s+|final\s+)?answer\s*(?:is|would be)?\s*[:\-]?\s*)"
        rf"\(?\s*({letters.join(['[', ']'])})\s*\)?(?![A-Za-z])")
    marker = re.compile(rf"(?:^|\s)\(?({letters.join(['[', ']'])})[.)]\s")
    return whole, echo, phrase, marker


_MORE = re.compile(r"^\s*(?:,|/|;|\bor\b|\band\b|\bnot\b|\bbut\b)", re.IGNORECASE)


def extract_letter(text: str, letters: str = "ABCD") -> str | None:
    """The single option letter a reply clearly chooses, else ``None``."""
    cleaned = re.sub(r"[*_`]", "", text).strip()
    if not cleaned:
        return None
    whole, echo, phrase, marker = _forms(letters)
    first_line = cleaned.splitlines()[0].strip()
    if (m := whole.fullmatch(first_line)) is not None:
        return m.group(1).upper()
    last_line = cleaned.splitlines()[-1].strip()
    if (m := whole.fullmatch(last_line)) is not None:
        return m.group(1).upper()  # reasoning first, then the answer alone on the last line
    if len({g.upper() for g in marker.findall(cleaned)}) >= 2:
        return None  # several options listed
    if (m := echo.match(first_line)) is not None and not re.search(r"\b(?:or|not)\b", first_line):
        return m.group(1).upper()
    decisive = {(p.group(1).upper(), p.end()) for p in phrase.finditer(cleaned)}
    letters_found = {letter for letter, _ in decisive}
    if len(letters_found) != 1:
        return None
    end = max(e for _, e in decisive)
    if _MORE.match(cleaned[end:]):
        return None
    return next(iter(letters_found))


@dataclass(frozen=True)
class Outcome:
    """A scored reply: which letter was chosen, whether that was clear, whether it was right."""

    letter: str | None
    valid: bool
    correct: bool


def score(q: Question, text: str) -> Outcome:
    """Score a reply against the question's answer. Unclear replies are invalid and wrong."""
    letter = extract_letter(text, option_letters(len(q.options)))
    return Outcome(letter, letter is not None, letter is not None and letter == q.answer)
