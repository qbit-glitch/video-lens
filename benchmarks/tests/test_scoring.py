"""Tests for the prompt, strict answer extraction, and scoring."""
from __future__ import annotations

import pytest

import benchmarks.vmme.scoring as scoring
from benchmarks.vmme.data import Question
from benchmarks.vmme.scoring import Outcome, build_prompt, extract_letter, prompt_hash, score


def question(answer: str = "C") -> Question:
    return Question("001-1", "001", "yt1", "Counting Problem", "Which is largest?",
                    ("A. Apples.", "B. Candles.", "C. Berries.", "D. All equal."), answer)


@pytest.mark.parametrize("text", [
    "C", "C.", "(C)", "**C**", "Answer: C", "The best answer is C.", "C. Berries",
    "The answer is **C**", "answer is (C)", "  c  ", "C\n\nBecause the berries dominate.",
    "The correct answer is C", "Final answer: C", "C) Berries",
])
def test_decisive_answers_extract_c(text: str) -> None:
    assert extract_letter(text) == "C"


@pytest.mark.parametrize("text", [
    "The answer is not A", "A or B", "Either A or C", "I cannot determine this", "",
    "   ", "Looking at the frames, option B seems plausible but A is also possible",
    "The answer is A or B", "The best answer is C, not A", "E", "The answer is E",
    "A. Apples. B. Candles. C. Berries.", "None of the above", "Answer: none",
    "I'd say B and C are both fine",
])
def test_ambiguous_or_missing_answers_are_none(text: str) -> None:
    assert extract_letter(text) is None


def test_lowercase_letter_counts_only_as_the_whole_answer() -> None:
    assert extract_letter("c") == "C"
    assert extract_letter("a quick look suggests nothing") is None


@pytest.mark.parametrize("text", [
    "The answer is a bit unclear", "The best answer is a tie", "The answer is a toss-up",
    "answer: a little of both", "The correct answer is c",
])
def test_lowercase_letter_after_a_phrase_is_not_taken_as_an_option(text: str) -> None:
    """'a' is an English article; only an uppercase letter is decisive after 'answer is'."""
    assert extract_letter(text) is None


def test_score_distinguishes_invalid_from_wrong_from_correct() -> None:
    assert score(question("C"), "C") == Outcome("C", True, True)
    assert score(question("C"), "B") == Outcome("B", True, False)
    assert score(question("C"), "I cannot tell") == Outcome(None, False, False)
    assert score(question("C"), "A or C") == Outcome(None, False, False)


def test_prompt_contains_every_option_and_the_instruction() -> None:
    text = build_prompt(question())
    assert text.startswith(scoring.PROMPT_INSTRUCTION)
    for option in question().options:
        assert option in text
    assert "Which is largest?" in text and text.rstrip().endswith("The best answer is:")


def test_prompt_hash_changes_when_the_instruction_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    before = prompt_hash()
    assert len(before) == 64 and prompt_hash() == before
    monkeypatch.setattr(scoring, "PROMPT_INSTRUCTION", scoring.PROMPT_INSTRUCTION + " Be brief.")
    assert prompt_hash() != before


def five_option_question(answer: str = "E") -> Question:
    return Question("m-1", "m", "yt", "Chemistry", "Which?",
                    ("A. one", "B. two", "C. three", "D. four", "E. five"), answer)


def test_four_option_prompt_is_unchanged() -> None:
    expected = ("Select the best answer to the following multiple-choice question based on the "
                "video. Respond with only the letter (A, B, C, or D) of the correct option.\n"
                "Which is largest?\nA. Apples.\nB. Candles.\nC. Berries.\nD. All equal.\n"
                "The best answer is:")
    assert build_prompt(question()) == expected


def test_prompt_lists_every_letter_for_five_options() -> None:
    assert "(A, B, C, D, or E)" in build_prompt(five_option_question())


def test_prompt_lists_two_letters_for_two_options() -> None:
    q = Question("m-2", "m", "yt", "t", "Q?", ("A. yes", "B. no"), "A")
    assert "(A or B)" in build_prompt(q)


def test_score_accepts_the_fifth_letter_when_there_are_five_options() -> None:
    assert score(five_option_question("E"), "The answer is E.") == Outcome("E", True, True)
    assert score(five_option_question("A"), "E") == Outcome("E", True, False)


def test_score_rejects_a_letter_beyond_the_options() -> None:
    assert score(question("C"), "E") == Outcome(None, False, False)


@pytest.mark.parametrize("text", [
    "The lamp's field ionizes the gas. Option D matches this.\n\nD",
    "Reasoning about the beam.\n\nD \n",
    "Some analysis with B and C mentioned.\n\n(D)",
    "Analysis.\n\n**D**",
])
def test_a_reply_that_ends_with_a_lone_letter_line_chooses_that_letter(text: str) -> None:
    assert extract_letter(text) == "D"


@pytest.mark.parametrize("text", [
    "Analysis.\n\nD or B",
    "Analysis ending in prose, maybe D",
    "Analysis.\n\nE",
    "A\n\nD",
])
def test_a_lone_last_line_does_not_rescue_unclear_replies(text: str) -> None:
    assert extract_letter(text) in (None, "A") and extract_letter(text) != "D"


def test_watch_hash_ignores_the_evidence_wording_and_evidence_hash_includes_it(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.vmme.scoring as scoring
    watch, evidence = prompt_hash("watch"), prompt_hash("evidence")
    assert watch == prompt_hash() and watch != evidence
    monkeypatch.setattr(scoring, "VIDEO_LENS_PREAMBLE_EVIDENCE",
                        scoring.VIDEO_LENS_PREAMBLE_EVIDENCE + " changed")
    assert prompt_hash("watch") == watch  # experiments frozen before this variant still verify
    assert prompt_hash("evidence") != evidence


def test_unknown_prompt_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="variant"):
        prompt_hash("nope")
