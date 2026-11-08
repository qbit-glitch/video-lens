"""Tests for the generated report."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmarks.vmme.data import Question
from benchmarks.vmme.orchestrate import RunSummary
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.published import PublishedResult, UnsourcedResult
from benchmarks.vmme.report import build_report
from benchmarks.vmme.runner import ARMS, RunResult
from benchmarks.vmme.select import Selection
from benchmarks.vmme.split import Split

VIDEOS = [f"{i:03d}" for i in range(12)]


def questions() -> dict[str, Question]:
    out = {}
    for v in VIDEOS:
        for j in (1, 2, 3):
            qid = f"{v}-{j}"
            out[qid] = Question(qid, v, f"yt{v}", "OCR Problems" if j == 1 else "Counting Problem",
                                "Q?", ("A. a", "B. b"), "A")
    return out


def results(winner: str = "video_lens") -> list[RunResult]:
    rows = []
    for qid in questions():
        for arm in ARMS:
            ok = (arm == winner) or (int(qid[:3]) + int(qid[-1])) % 3 == 0
            rows.append(RunResult(
                question_id=qid, arm=arm, text="A", letter="A" if ok else "B", valid=True,
                correct=ok, turns=2, seconds=12.0, input_tokens=5, output_tokens=7,
                cache_read_tokens=100, cache_write_tokens=20, cost_list_usd=0.05,
                isolation_problems=(), error=None, limit_reset=None, attempt=1, finished_at=1.0,
                tool_calls=3 if arm != "blind" else 0))
    return rows


def prepared() -> dict[str, Prepared]:
    return {v: Prepared(v, Path("/v.mp4"), Path("/c"), 8, 6, Path("/f"), (), (), Path("/t"),
                        20.0, "present", 300.0, "id") for v in VIDEOS[:-1]}


def published() -> list[PublishedResult]:
    return [PublishedResult("ExampleVLM", "An Example Paper", "ICLR", 2025, "medium",
                            "no_subtitles", 55.0, "https://arxiv.org/abs/2400.0",
                            "ExampleVLM gets 55.0 on medium", "2026-11-08",
                            locator="Table 2, medium, w/o subs")]


def report(**kw: Any) -> str:
    params: dict[str, Any] = dict(
        results=results(), questions=questions(),
        domains={v: "Knowledge" for v in VIDEOS},
        split=Split(7, tuple(VIDEOS[:3]), tuple(VIDEOS[3:]), {"range": [270, 330]}),
        selection=Selection((), {"900": "outside range", "901": "wrong class"}),
        summary=RunSummary(144, 0, 0, 0.0, "finished"), prepared=prepared(),
        published=published(), protocol={"git_commit": "abc1234", "model": "claude-sonnet-5-5"},
        partial=False)
    params.update(kw)
    return build_report(**params)


def test_report_lists_every_arm_even_the_losers() -> None:
    text = report(results=results(winner="uniform"))
    for arm in ARMS:
        assert f"| {arm} |" in text
    assert "worse" in text  # video_lens loses to uniform and the report says so


def test_report_contains_the_setup_difference_caveat_and_exclusions() -> None:
    text = report()
    assert "different setup" in text.lower()
    assert "outside range: 1" in text and "wrong class: 1" in text
    assert "selection.json" in text  # the full list of excluded videos lives there
    assert "011" in text  # selected but not prepared: named individually
    assert "git_commit" in text and "abc1234" in text and "claude-sonnet-5-5" in text


def test_partial_run_is_bannered() -> None:
    assert "PARTIAL" in report(partial=True, summary=RunSummary(40, 0, 2, 120.0, "wall_clock"))
    assert "PARTIAL" not in report(partial=False)


def test_report_is_deterministic_for_fixed_input() -> None:
    assert report() == report()


def test_report_without_published_rows_says_so() -> None:
    text = report(published=[])
    assert "no published results" in text.lower()


def test_report_refuses_unvalidated_published_rows() -> None:
    with pytest.raises(UnsourcedResult):
        report(published=[{"model": "X", "accuracy": 99.0}])


def test_report_has_breakdowns_costs_and_paired_comparisons() -> None:
    text = report()
    assert "OCR Problems" in text and "Counting Problem" in text and "Knowledge" in text
    assert "video_lens vs blind" in text and "McNemar" in text
    assert "tool calls" in text.lower() and "tokens" in text.lower()
    assert "ingest" in text.lower()
    assert "limitations" in text.lower()


def test_report_shows_interruptions() -> None:
    text = report(summary=RunSummary(100, 4, 3, 5400.0, "wall_clock"))
    assert "wall_clock" in text and "5400" in text and "3" in text


def test_report_works_with_no_results_at_all() -> None:
    text = report(results=[], prepared={})
    assert "no usable results" in text.lower()


def test_exclusions_are_summarised_but_unavailable_videos_are_named() -> None:
    many = {f"{i:04d}": "outside range" for i in range(300)}
    many.update({"7001": "duration unknown", "7002": "wrong class"})
    text = report(selection=Selection((), many))
    assert "outside range: 300" in text and "duration unknown: 1" in text
    assert "7001" in text  # dropped because its duration could not be probed: named
    assert "0150" not in text  # ordinary out-of-range videos are not listed one by one


def test_headline_names_the_best_arm_so_a_loss_cannot_hide() -> None:
    text = report(results=results(winner="uniform"))
    headline = text.split("## Protocol")[0]
    assert "best arm" in headline.lower() and "uniform" in headline
    assert "worse" in headline


def test_arms_are_compared_over_the_same_questions_and_failures_are_shown() -> None:
    rows = results(winner="video_lens")
    rows += [replace(r, question_id="999-1") for r in rows if r.question_id == "000-1"
             and r.arm in ("blind", "video_lens")]  # an extra question two arms answered
    text = report(results=rows)
    assert "every arm answered" in text and "left out" in text
    table = [line for line in text.splitlines() if line.startswith("| ") and "blind" in line][0]
    assert table.split("|")[2].strip() == "36"  # n over the common set, not 37


def test_timeouts_show_up_as_method_failures_and_cannot_win_the_headline() -> None:
    rows = []
    for r in results(winner="uniform"):
        if r.arm == "video_lens" and int(r.question_id[:3]) % 2 == 0:
            r = replace(r, valid=False, correct=False, letter=None, text="[timed out]",
                        error_kind="method_failure")
        rows.append(r)
    text = report(results=rows)
    assert "method failures" in text.lower()
    head = text.split("## Protocol")[0]
    assert "Best arm by accuracy: **uniform**" in head


def test_run_history_lists_every_invocation() -> None:
    history = [{"started": "2026-11-09T01:00:00+00:00", "stopped_reason": "interrupted",
                "done": 40, "failed": 1, "method_failures": 2, "paused_seconds": 30.0,
                "elapsed_s": 1800.0},
               {"started": "2026-11-09T03:00:00+00:00", "stopped_reason": "finished",
                "done": 104, "failed": 0, "method_failures": 3, "paused_seconds": 0.0,
                "elapsed_s": 5400.0}]
    text = report(history=history)
    assert "interrupted" in text and "2026-11-09T01:00:00" in text and "5400" in text


def test_report_shows_the_frame_count_offered_to_the_frame_arms() -> None:
    text = report()
    assert "frames offered" in text.lower() and "8" in text


def test_report_prints_the_quote_and_locator_of_every_published_number() -> None:
    text = report()
    assert "ExampleVLM gets 55.0 on medium" in text and "Table 2, medium, w/o subs" in text


def test_caveat_states_which_way_the_sample_is_probably_biased() -> None:
    text = report().lower()
    assert "shorter end" in text and "easier" in text
