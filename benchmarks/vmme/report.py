"""Turn stored results into the benchmark report.

Nothing here is typed by hand: every number and every verdict is computed from the results.
Every arm and every claim is printed, including the ones that lose.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence

from benchmarks.vmme.claims import compare_arms, compare_published
from benchmarks.vmme.data import Question
from benchmarks.vmme.orchestrate import RunSummary
from benchmarks.vmme.prepare import Prepared
from benchmarks.vmme.published import PublishedResult, UnsourcedResult
from benchmarks.vmme.runner import ARMS, Arm, RunResult
from benchmarks.vmme.select import Selection
from benchmarks.vmme.split import Split
from benchmarks.vmme.stats import (
    Accuracy,
    Paired,
    accuracy,
    breakdown,
    common_questions,
    paired,
    usable_by_question,
)

__all__ = ["build_report"]

CAVEAT = (
    "These published numbers come from the full medium split (about 900 questions over 300 "
    "videos of 4 to 15 minutes), with each paper's own prompt, frame budget and model. This "
    "run used a sample of videos of about 5 minutes, one prompt, and a Claude model driven "
    "through Claude Code. It is a different setup, so a difference of a few points in either "
    "direction cannot be taken as evidence. Videos of about 5 minutes sit at the shorter end of "
    "the medium class and are probably easier than the class average, so a score here is weaker "
    "evidence than the same score on the full split. Each arm is compared only with the setting "
    "it matches: video_lens, which is given the speech, with the 'with subtitles' rows, and the "
    "frames-only arm with the 'without subtitles' rows."
)
VIDEO_MME = "lmms-eval/Video-MME"
CAVEAT_OTHER = (
    "Published numbers, when present, come from each paper's own prompt, frame budget and model; "
    "this run used one prompt and a Claude model driven through Claude Code on a sample, so a "
    "difference of a few points in either direction cannot be taken as evidence.")
LIMITATIONS = (
    "- The sample is small, so only large differences are detectable; the intervals say how large.",
    "- The three questions about a video are correlated; claims use intervals that resample "
    "whole videos.",
    "- All arms use the same Claude model and prompt; only the way the video is given differs. "
    "Other models would behave differently.",
    "- Video-MME is public and may appear in a model's training data; the blind arm shows how "
    "much can be answered without the video.",
    "- The frame arms are offered as many frames as video-lens kept for the same video; how "
    "many they actually viewed is shown as tool calls per question.",
    "- A usage-limit pause, a crash or an isolation failure is retried and never counted as a "
    "wrong answer; a timeout or error by the method itself is scored as a wrong answer after "
    "one retry and is shown as a method failure.",
    "- The video-lens arm works on a metadata-free copy of the video, without web access, so it "
    "cannot look the video up.",
)


def _isolation(check: object) -> str:
    """How a run's pre-run isolation check shows in the history table."""
    if isinstance(check, dict) and check.get("ok"):
        return "passed (" + ", ".join(str(a) for a in check.get("arms", [])) + ")"
    return "not recorded"


def _pct(x: float) -> str:
    return f"{x * 100:.1f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _arm_rows(results: Sequence[RunResult], accs: Mapping[Arm, Accuracy],
              common: set[str]) -> list[list[str]]:
    rows = []
    for arm in ARMS:
        a = accs[arm]
        used = [r for q, r in usable_by_question(results, arm).items() if q in common]
        if not used:
            rows.append([arm, "0", "-", "-", "no usable results", "-", "-", "-", "-", "-"])
            continue
        tokens = [r.input_tokens + r.cache_read_tokens + r.cache_write_tokens + r.output_tokens
                  for r in used]
        failures = sum(r.error_kind == "method_failure" for r in used)
        rows.append([
            arm, str(a.n), str(a.k), _pct(a.p),
            f"{_pct(a.c_lo)} to {_pct(a.c_hi)} (Wilson {_pct(a.lo)} to {_pct(a.hi)})",
            f"{a.invalid} ({_pct(a.invalid / a.n)}%)", str(failures),
            f"{_mean([r.tool_calls for r in used]):.1f}",
            f"{_mean([r.seconds for r in used]):.0f}", f"{_mean(tokens):,.0f}",
        ])
    return rows


def _breakdown_section(title: str, results: Sequence[RunResult],
                       questions: Mapping[str, Question],
                       key: Callable[[Question], str]) -> list[str]:
    per_arm = {arm: {r.group: r for r in breakdown(results, questions, arm, key)} for arm in ARMS}
    groups = sorted({g for rows in per_arm.values() for g in rows})
    if not groups:
        return [f"### {title}", "", "No usable results.", ""]
    rows = []
    for group in groups:
        cells = [group]
        for arm in ARMS:
            row = per_arm[arm].get(group)
            cells.append("-" if row is None else
                         f"{_pct(row.p)}% (n={row.n}{', too few' if row.too_few else ''})")
        rows.append(cells)
    return [f"### {title}", "", *_table(["group", *ARMS], rows), ""]


def build_report(*, results: Sequence[RunResult], questions: Mapping[str, Question],
                 domains: Mapping[str, str], split: Split, selection: Selection,
                 summary: RunSummary | None, prepared: Mapping[str, Prepared],
                 published: Sequence[PublishedResult], protocol: Mapping[str, str],
                 partial: bool, history: Sequence[Mapping[str, object]] = ()) -> str:
    """The full report as markdown."""
    if not all(isinstance(p, PublishedResult) for p in published):
        raise UnsourcedResult("published results must be validated PublishedResult objects")
    common = common_questions(results, ARMS)
    seen = {r.question_id for r in results}
    accs: dict[Arm, Accuracy] = {arm: accuracy(results, arm, question_ids=common) for arm in ARMS}
    others: list[Arm] = [arm for arm in ARMS if arm != "video_lens"]
    pairs: dict[Arm, Paired] = {arm: paired(results, "video_lens", arm) for arm in others
                                if accs["video_lens"].n and accs[arm].n}
    arm_claims = compare_arms(pairs)
    claims = arm_claims + compare_published(accs, published)
    lens = accs["video_lens"]

    dataset = str(split.criteria.get("dataset", VIDEO_MME))
    video_mme = dataset == VIDEO_MME
    title = ("video-lens on Video-MME: stage 1 (videos of about 5 minutes)" if video_mme
             else f"video-lens on {dataset}")
    out: list[str] = [f"# {title}", ""]
    if partial:
        out += ["> **PARTIAL RESULTS.** Not every selected question was answered by every arm "
                "(the run did not finish, or some selected videos were not prepared); numbers "
                "cover only what was answered.", ""]
    out += ["## Headline", ""]
    if lens.n:
        out.append(f"video_lens answered {lens.k} of {lens.n} questions correctly: "
                   f"**{_pct(lens.p)}%** (95% interval {_pct(lens.c_lo)} to {_pct(lens.c_hi)}).")
        best = max((arm for arm in ARMS if accs[arm].n), key=lambda arm: accs[arm].p)
        out.append(f"Best arm by accuracy: **{best}** ({_pct(accs[best].p)}%).")
        counts = Counter(c.verdict for c in claims)
        out.append("Verdicts: " + (", ".join(f"{n} {v}" for v, n in sorted(counts.items()))
                                   or "no comparisons available") + ".")
    else:
        out.append("video_lens has no usable results yet.")
    out += ["", "## Protocol and reproducibility", "",
            *_table(["item", "value"], [[k, protocol[k]] for k in sorted(protocol)]), ""]
    fetched_missing = sorted(set(split.dev + split.test) - set(prepared))
    reasons = Counter(selection.excluded.values())
    named = sorted(k for k, v in selection.excluded.items()
                   if v not in ("wrong class", "outside range")
                   and not v.startswith("not sampled"))
    out += ["## Selection and exclusions", "",
            f"- Videos: {len(split.dev)} dev, {len(split.test)} test (split seed {split.seed}).",
            f"- Selection criteria: {split.criteria}",
            f"- Excluded by the selection ({len(selection.excluded)}), by reason: "
            + (", ".join(f"{reason}: {n}" for reason, n in sorted(reasons.items())) or "none")
            + ". The full list is in `selection.json`.",
            "- Dropped because they could not be probed or fetched, named here: "
            + (", ".join(named) or "none"),
            f"- Selected but not prepared (unavailable or undecodable) ({len(fetched_missing)}): "
            + (", ".join(fetched_missing) or "none"), ""]
    out += ["## Results by arm", "",
            *_table(["arm", "n", "correct", "accuracy %", "95% interval (videos resampled)",
                     "invalid answers", "method failures", "tool calls", "seconds", "tokens"],
                    _arm_rows(results, accs, common)), "",
            f"Accuracy is computed over the {len(common)} questions that every arm answered. "
            "A timeout or error by the method counts as a wrong answer (a method failure); "
            f"{len(seen - common)} question(s) were left out because an arm had an "
            "infrastructure failure or has not been run yet.", ""]
    if not any(a.n for a in accs.values()):
        out += ["There are no usable results.", ""]
    out += ["## Paired comparisons", ""]
    out += [f"- {c.text} → **{c.verdict}**" for c in arm_claims] or ["No paired comparisons yet."]
    out += [""]
    out += ["## Breakdowns", ""]
    out += _breakdown_section("By task type", results, questions, lambda q: q.task_type)
    out += _breakdown_section("By domain", results, questions,
                              lambda q: domains.get(q.video_key, "unknown"))
    ingest = [p.ingest_seconds for p in prepared.values()]
    out += ["## Cost and time", "",
            f"- video-lens ingest: mean {sum(ingest) / len(ingest):.0f} s per video over "
            f"{len(ingest)} videos (paid once, before questions)." if ingest
            else "- No ingest timings recorded.",
            *([f"- Frames offered to the frame arms (K) per video: min {min(ks)}, median "
               f"{sorted(ks)[len(ks) // 2]}, max {max(ks)}; the tool-call column shows how many "
               "files each arm actually opened."] if (ks := [p.k for p in prepared.values()])
              else []),
            "- Token counts above are per question. Runs use the subscription, so nothing is "
            "billed per token; the list-price equivalent is recorded in the raw results.", ""]
    out += ["## Run history", ""]
    if history:
        out += _table(["started", "stopped because", "completed", "gave up", "method failures",
                       "paused s", "elapsed s", "isolation check"],
                      [[str(h.get("started", "")), str(h.get("stopped_reason", "")),
                        str(h.get("done", "")), str(h.get("failed", "")),
                        str(h.get("method_failures", "")),
                        f"{float(str(h.get('paused_seconds', 0))):.0f}",
                        f"{float(str(h.get('elapsed_s', 0))):.0f}",
                        _isolation(h.get("isolation_check"))] for h in history]) + [""]
    if summary is None and not history:
        out += ["No run summary recorded.", ""]
    elif summary is None:
        pass
    else:
        out += [f"- Stopped because: **{summary.stopped_reason}**",
                f"- Completed {summary.done}, skipped (already done) {summary.skipped}, "
                f"gave up on {summary.failed}",
                f"- Time paused for usage limits: {summary.paused_seconds:.0f} s", ""]
    out += ["## Comparison with published results", "", CAVEAT if video_mme else CAVEAT_OTHER, ""]
    if published:
        out += _table(["model", "paper", "venue", "year", "split", "setting", "accuracy %",
                       "locator", "source", "retrieved"],
                      [[p.model, p.paper, p.venue, str(p.year), p.split, p.setting,
                        f"{p.accuracy:.1f}", p.locator, p.source_url, p.retrieved_on]
                       for p in published])
        out += ["", "Verbatim quotes:", ""]
        out += [f"- {p.model} ({p.locator}): \"{p.quote}\"" for p in published]
    else:
        out.append("No published results have been added to the registry yet, so no comparison "
                   "with the literature is made.")
    out += ["", "## Claims", ""]
    out += [f"- **{c.verdict}**: {c.text}" for c in claims] or ["No claims could be evaluated."]
    limits = LIMITATIONS if video_mme else tuple(
        line.replace("Video-MME is public", f"{dataset} is public") for line in LIMITATIONS
        if "three questions about a video" not in line)
    out += ["", "## Limitations", "", *limits, ""]
    return "\n".join(out)
