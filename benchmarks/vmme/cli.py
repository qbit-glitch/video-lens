"""Command line for the benchmark: select, fetch, prepare, pilot, freeze, run, report."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import signal
import subprocess  # noqa: S404
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from benchmarks.vmme import state
from benchmarks.vmme.acquire import CHUNKS, build_zip_index, fetch_all, remote_zip_opener
from benchmarks.vmme.canary import CanaryFailed, run_canary
from benchmarks.vmme.cli_datasets import DATASETS, fetch_dataset, select_dataset, write_fetched
from benchmarks.vmme.data import DataError, Question, VideoMeta, load_metadata
from benchmarks.vmme.orchestrate import RunSummary, run_all
from benchmarks.vmme.prepare import prepare_all
from benchmarks.vmme.published import UnsourcedResult, load_published
from benchmarks.vmme.report import build_report
from benchmarks.vmme.runner import ARMS, RunConfig, RunResult, run_one
from benchmarks.vmme.schedule import make_schedule
from benchmarks.vmme.scoring import VARIANTS
from benchmarks.vmme.select import Selection, choose_range, fetch_durations, select_videos
from benchmarks.vmme.split import (
    Split,
    SplitFrozen,
    SplitTampered,
    load_split,
    make_split,
    write_split,
)
from benchmarks.vmme.store import ResultStore
from video_lens.config import Settings, load_settings

__all__ = ["main"]

logger = logging.getLogger(__name__)

_EXPECTED_ERRORS = (CanaryFailed, state.FreezeError, SplitFrozen, SplitTampered, DataError,
                    UnsourcedResult, FileNotFoundError)
_REPO = Path(__file__).resolve().parents[2]


def install_stop_handlers() -> dict[int, Any]:
    """Make SIGINT and SIGTERM raise ``KeyboardInterrupt`` in the main thread.

    Background jobs ignore SIGINT by default and a plain ``kill`` sends SIGTERM; both must reach
    the orchestrator's interrupt path, which kills the running claude processes and flushes.
    Returns the previous handlers so callers can restore them.
    """
    def stop(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous: dict[int, Any] = {sig: signal.getsignal(sig)
                                for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, stop)
    return previous


def _err(message: str) -> None:
    sys.stderr.write(f"error: {message}\n")


def _paths(args: argparse.Namespace) -> state.Paths:
    """Each dataset has its own results and work folders (Video-MME keeps the original ones)."""
    legacy = args.dataset == "videomme"
    results = args.results_dir or str(_REPO / "benchmarks/results" / ("stage1" if legacy
                                                                      else args.dataset))
    work = args.work_dir or str(_REPO / "benchmarks/work" / ("" if legacy else args.dataset))
    published = args.published or str(_REPO / "benchmarks/data" / (
        "published_videomme.json" if legacy else f"published_{args.dataset}.json"))
    return state.Paths(Path(results).resolve(), Path(work).resolve(), Path(published).resolve())


def _settings(args: argparse.Namespace, paths: state.Paths) -> Settings:
    return load_settings({"VIDEO_LENS_CACHE": str(paths.work / "cache"),
                          "VIDEO_LENS_WHISPER_MODEL": args.whisper_model})


def _config(args: argparse.Namespace, paths: state.Paths, work: str) -> RunConfig:
    return RunConfig(claude_bin=args.claude, model=args.model, effort=args.effort or None,
                     timeout_s=args.timeout, system_prompt=state.SYSTEM_PROMPT,
                     video_lens_project=Path(args.repo).resolve(), work_root=paths.work / work,
                     pass_env_prefixes=tuple(args.pass_env_prefix),
                     video_lens_variant=args.video_lens_variant)


def _inputs(args: argparse.Namespace, paths: state.Paths) -> dict[str, str]:
    """The pinned inputs as they are right now (see :func:`state.current_inputs`)."""
    return state.current_inputs(paths, state.load_prepared(paths.work), effort=args.effort,
                                timeout_s=args.timeout, whisper_model=args.whisper_model,
                                claude_version=_claude_version(args.claude),
                                variant=args.video_lens_variant)


def _claude_version(claude: str) -> str:
    done = subprocess.run([claude, "--version"], capture_output=True, text=True,  # noqa: S603
                          timeout=30, check=False)
    return done.stdout.strip() or "unknown"


def _out(text: str) -> None:
    sys.stdout.write(text + "\n")


def cmd_select(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths = _paths(args)
    if paths.split.exists():
        raise SplitFrozen(f"{paths.split} already exists: the selection is frozen")
    if args.dataset != "videomme":
        _out(select_dataset(args.dataset, paths, max_videos=args.max_videos, seed=args.seed,
                            dev_fraction=args.dev_fraction, deps=deps))
        return 0
    videos = load_metadata(paths.work, Path(args.metadata) if args.metadata else None)
    durations = fetch_durations(videos, paths.work / "durations.json",
                                extractor=deps.get("extractor"), workers=args.workers)
    low, high = choose_range(videos, durations, minimum=args.min_videos)
    selection = select_videos(videos, durations, low, high)
    criteria: dict[str, object] = {"range": [low, high], "class": "medium",
                                   "dataset": "lmms-eval/Video-MME"}
    if args.max_videos and len(selection.selected) > args.max_videos:
        keep = set(random.Random(args.seed).sample(  # noqa: S311  (reproducible, not security)
            sorted(v.video_key for v in selection.selected), args.max_videos))
        dropped = {v.video_key: "not sampled (max-videos)" for v in selection.selected
                   if v.video_key not in keep}
        selection = Selection(tuple(v for v in selection.selected if v.video_key in keep),
                              {**selection.excluded, **dropped})
        criteria["max_videos"] = args.max_videos
    split = make_split([v.video_key for v in selection.selected], args.seed, args.dev_fraction,
                       criteria)
    state.save_selection(paths.selection, selection.selected, durations, selection.excluded,
                         (low, high), "medium")
    checksum = write_split(split, paths.split)
    _out(f"range {low:.0f}-{high:.0f} s: {len(selection.selected)} videos "
         f"({len(split.dev)} dev, {len(split.test)} test), {len(selection.excluded)} excluded; "
         f"split checksum {checksum[:12]}")
    return 0


def cmd_fetch(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths = _paths(args)
    videos, _d, _x, _r = state.load_selection(paths.selection)
    if args.dataset != "videomme":
        got = fetch_dataset(args.dataset, videos, paths, _settings(args, paths),
                            workers=args.workers, deps=deps)
    else:
        opener = deps.get("opener", remote_zip_opener)
        index = build_zip_index(CHUNKS, opener)
        got = fetch_all(videos, paths.work / "videos", index, _settings(args, paths),
                        workers=args.workers, opener=opener, ytdlp_fallback=not args.no_fallback)
    ok = write_fetched(paths.work / "fetched.json", got)
    _out(f"fetched {ok} of {len(got)} videos; failures are listed in {paths.work / 'fetched.json'}")
    return 0 if ok else 1


def cmd_prepare(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths = _paths(args)
    videos, _d, _x, _r = state.load_selection(paths.selection)
    fetched = json.loads((paths.work / "fetched.json").read_text(encoding="utf-8"))
    items = [(v, Path(fetched[v.video_key]["path"])) for v in videos
             if fetched.get(v.video_key, {}).get("path")]
    done = prepare_all(items, paths.work / "prepared", _settings(args, paths), workers=args.workers)
    _out(f"prepared {len(done)} of {len(items)} videos (ingest mean "
         f"{sum(p.ingest_seconds for p in done.values()) / max(1, len(done)):.0f} s)")
    return 0 if done else 1


def _questions(videos: Sequence[VideoMeta], keys: Sequence[str],
               ready: Sequence[str]) -> list[Question]:
    wanted = set(keys) & set(ready)
    return [q for v in videos if v.video_key in wanted for q in v.questions]


def _run_schedule(args: argparse.Namespace, paths: state.Paths, questions: list[Question],
                  store: ResultStore, seed: int, wall_clock_s: float, progress: Path,
                  deps: dict[str, Any], work: str) -> RunSummary:
    prepared = state.load_prepared(paths.work)
    schedule = make_schedule(questions, ARMS, seed)
    run_fn: Callable[..., RunResult] = deps.get("run_fn", run_one)
    return run_all(schedule, prepared, _config(args, paths, work), store, workers=args.workers,
                   wall_clock_s=wall_clock_s, progress_path=progress, run_fn=run_fn)


def cmd_pilot(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    if args.split != "dev":
        _err("the pilot only runs on the dev split; the test split is touched once, by `run`")
        return 2
    paths = _paths(args)
    videos, _d, _x, _r = state.load_selection(paths.selection)
    split = load_split(paths.split)
    ready = list(state.load_prepared(paths.work))
    pool = sorted(_questions(videos, split.dev, ready), key=lambda q: q.question_id)
    chosen = random.Random(args.seed).sample(pool, min(args.questions, len(pool)))  # noqa: S311
    store = ResultStore(paths.pilot / "results.jsonl")
    summary = _run_schedule(args, paths, chosen, store, args.seed, args.hours * 3600,
                            paths.pilot / "progress.json", deps, "pilot-runs")
    results = store.load()
    for arm in ARMS:
        rows = [r for r in results if r.arm == arm and r.error is None]
        if rows:
            seconds = sum(r.seconds for r in rows) / len(rows)
            tokens = sum(r.input_tokens + r.cache_read_tokens + r.cache_write_tokens
                         + r.output_tokens for r in rows) // len(rows)
            tools = sum(r.tool_calls for r in rows) / len(rows)
            _out(f"{arm:15s} runs={len(rows):3d} mean {seconds:5.0f} s  tokens {tokens:>8,}  "
                 f"tools {tools:.1f}")
    util = [r for r in results if r.five_hour_utilization is not None]
    if util:
        last = util[-1]
        _out(f"5-hour window: {last.five_hour_utilization:.0%} used; resets at epoch "
             f"{last.five_hour_resets_at}")
    _out(f"pilot finished: done={summary.done} failed={summary.failed} ({summary.stopped_reason})")
    return 0 if summary.failed == 0 else 1


def cmd_freeze(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths, repo = _paths(args), Path(args.repo)
    if paths.freeze.exists():
        raise state.FreezeError(f"{paths.freeze} already exists; the experiment is frozen")
    dirty = state.dirty_files(repo, paths.results)
    if dirty:
        raise state.FreezeError("uncommitted changes in the repository: " + ", ".join(dirty[:5]))
    load_split(paths.split)  # raises SplitTampered if the file was edited
    record = state.make_freeze(
        head=state.git_head(repo), split_sum=state.split_checksum(paths.split), model=args.model,
        schedule_seed=args.seed, max_hours=args.hours, inputs=_inputs(args, paths))
    paths.freeze.write_text(json.dumps(record, indent=1), encoding="utf-8")
    _out(f"frozen at {record['git_commit'][:10]} with model {record['model']}; commit "
         f"{paths.freeze.name} before running")
    return 0


def cmd_run(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths, repo = _paths(args), Path(args.repo)
    freeze = state.check_freeze(
        paths, args.model, dirty=state.dirty_files(repo, paths.results),
        code_changes=state.changed_since(repo, _frozen_commit(paths), paths.results),
        inputs=_inputs(args, paths))
    history = state.load_history(paths.history)
    budget = state.remaining_seconds(float(freeze["max_hours"]), history)
    if budget <= 0:
        raise state.FreezeError(f"the frozen {freeze['max_hours']} h budget is used up "
                                f"({sum(float(h.get('elapsed_s', 0)) for h in history):.0f} s)")
    wall = min(budget, args.hours * 3600) if args.hours is not None else budget
    videos, _d, _x, _r = state.load_selection(paths.selection)
    split = load_split(paths.split)
    questions = _questions(videos, split.test, list(state.load_prepared(paths.work)))
    store = ResultStore(paths.results_jsonl)
    canary = run_canary(_config(args, paths, "canary"), state.load_prepared(paths.work),
                        results_dir=paths.results, repo=repo,
                        execute=deps.get("canary_execute"))
    _out(f"isolation check passed ({', '.join(canary.arms)}; {', '.join(canary.locations)})")
    summary = _run_schedule(args, paths, questions, store, int(freeze["schedule_seed"]), wall,
                            paths.progress, deps, "runs")
    paths.summary.write_text(json.dumps(summary.__dict__, indent=1), encoding="utf-8")
    state.append_history(paths.history, {**summary.__dict__, "budget_s": wall,
                                         "isolation_check": canary.to_dict()})
    _out(f"run {summary.stopped_reason}: done={summary.done} skipped={summary.skipped} "
         f"failed={summary.failed} method_failures={summary.method_failures} "
         f"paused={summary.paused_seconds:.0f}s")
    return 0


def _frozen_commit(paths: state.Paths) -> str:
    if not paths.freeze.exists():
        raise state.FreezeError("there is no freeze record; run `freeze` first")
    return str(json.loads(paths.freeze.read_text(encoding="utf-8"))["git_commit"])


def _write_csv(path: Path, results: Sequence[RunResult]) -> None:
    fields = ["question_id", "arm", "correct", "valid", "letter", "turns", "tool_calls", "seconds",
              "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
              "cost_list_usd", "attempt", "error", "isolation_problems", "tool_names"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for r in results:
            row = r.to_dict()
            joined = ("isolation_problems", "tool_names")
            writer.writerow([";".join(row[f]) if f in joined else row[f] for f in fields])


def cmd_report(args: argparse.Namespace, deps: dict[str, Any]) -> int:
    paths = _paths(args)
    videos, _d, excluded, rng = state.load_selection(paths.selection)
    split: Split = load_split(paths.split)
    freeze = json.loads(paths.freeze.read_text(encoding="utf-8")) if paths.freeze.exists() else {}
    results = ResultStore(paths.results_jsonl).load()
    test_questions = {q.question_id: q for v in videos if v.video_key in split.test
                      for q in v.questions}
    history = state.load_history(paths.history)
    summary = (RunSummary(**json.loads(paths.summary.read_text(encoding="utf-8")))
               if paths.summary.exists() else None)
    expected = len(test_questions) * len(ARMS)
    done = len(ResultStore(paths.results_jsonl).completed())
    partial = summary is None or summary.stopped_reason != "finished" or done < expected
    protocol = {**{k: str(v) for k, v in freeze.items()}, "questions": str(len(test_questions)),
                "videos (test)": str(len(split.test)), "selection_range_s": str(rng)}
    text = build_report(
        results=results, questions=test_questions,
        domains={v.video_key: v.domain for v in videos}, split=split,
        selection=Selection(tuple(videos), excluded), summary=summary,
        prepared=state.load_prepared(paths.work),
        published=load_published(paths.published) if paths.published.exists() else [],
        protocol=protocol, partial=partial, history=history)
    paths.report.write_text(text, encoding="utf-8")
    _write_csv(paths.csv, results)
    _out(f"wrote {paths.report} ({'PARTIAL' if partial else 'complete'}) and {paths.csv.name}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.vmme",
                                     description="Video-MME benchmark for video-lens (stage 1).")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func: Callable[..., int], help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.set_defaults(func=func)
        p.add_argument("--dataset", choices=DATASETS, default="videomme",
                       help="each dataset has its own results and work folders")
        p.add_argument("--results-dir", default="")
        p.add_argument("--work-dir", default="")
        p.add_argument("--published", default="")
        p.add_argument("--repo", default=str(_REPO))
        p.add_argument("--claude", default="claude")
        p.add_argument("--model", default="claude-sonnet-5-5")
        p.add_argument("--effort", default="")
        p.add_argument("--timeout", type=int, default=900)
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--seed", type=int, default=state.DEFAULT_SEED)
        p.add_argument("--whisper-model", default="small")
        p.add_argument("--video-lens-variant", choices=VARIANTS, default="watch",
                       help="wording of the video_lens arm: watch (video_watch + drill-down) "
                            "or evidence (video_evidence); pinned by the freeze")
        p.add_argument("--pass-env-prefix", action="append", default=[],
                       help="also pass environment variables with this prefix to claude (tests)")
        return p

    s = add("select", cmd_select, "choose ~5-minute videos and freeze the dev/test split")
    s.add_argument("--metadata", default="")
    s.add_argument("--min-videos", type=int, default=30)
    s.add_argument("--max-videos", type=int, default=0,
                   help="keep only this many videos (a seeded sample, recorded); 0 = all")
    s.add_argument("--dev-fraction", type=float, default=0.25)
    f = add("fetch", cmd_fetch, "download the selected videos from the official zips")
    f.add_argument("--no-fallback", action="store_true")
    add("prepare", cmd_prepare, "run video-lens and build the control-arm inputs")
    p = add("pilot", cmd_pilot, "run a few dev questions to measure speed and limits")
    p.add_argument("--questions", type=int, default=10)
    p.add_argument("--split", default="dev")
    p.add_argument("--hours", type=float, default=1.0)
    fz = add("freeze", cmd_freeze, "record commit, split, prompt and model before the test run")
    fz.add_argument("--hours", type=float, default=5.0,
                    help="the total time budget of the test run, across all invocations")
    r = add("run", cmd_run, "the test run (refuses unless everything matches the freeze record)")
    r.add_argument("--hours", type=float, default=None,
                   help="optional cap for this invocation (never above the remaining budget)")
    add("report", cmd_report, "write report.md and results.csv from the stored results")
    return parser


def main(argv: Sequence[str] | None = None, *,
         extractor: Callable[[str], float | None] | None = None,
         run_fn: Callable[..., RunResult] | None = None,
         opener: Callable[[str], Any] | None = None,
         fetch_json: Callable[[str], Any] | None = None,
         url_opener: Callable[[str], Any] | None = None,
         canary_execute: Callable[..., tuple[int | None, str, str]] | None = None) -> int:
    """Run a command; returns the process exit code (2 for refusals and expected errors)."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    deps = {k: v for k, v in (("extractor", extractor), ("run_fn", run_fn), ("opener", opener),
                              ("fetch_json", fetch_json), ("url_opener", url_opener),
                              ("canary_execute", canary_execute))
            if v is not None}
    if args.command in ("run", "pilot"):
        install_stop_handlers()
    try:
        code: int = args.func(args, deps)
    except _EXPECTED_ERRORS as exc:
        _err(str(exc))
        return 2
    return code

