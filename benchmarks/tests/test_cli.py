"""Tests for the CLI: selection, the freeze guard, pilot, run, report."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.vmme.cli import main
from benchmarks.vmme.data import Question, VideoMeta
from benchmarks.vmme.prepare import prepare_video
from benchmarks.vmme.split import make_split, write_split
from benchmarks.vmme.state import Paths, load_selection, save_selection
from video_lens.config import load_settings

FAKE = str(Path(__file__).parent / "fake_claude.py")
MODEL = "claude-sonnet-5-5"


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,  # noqa: S603, S607
                         check=True)
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "T")
    (root / "code.py").write_text("x = 1\n")
    (root / ".gitignore").write_text("benchmarks/work/\n")  # as in the real repository
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def paths(repo: Path) -> Paths:
    bench = repo / "benchmarks"
    return Paths(results=bench / "results" / "stage1", work=bench / "work",
                 published=repo / "benchmarks" / "data" / "published.json")


def common(paths: Paths, repo: Path) -> list[str]:
    return ["--results-dir", str(paths.results), "--work-dir", str(paths.work), "--repo", str(repo),
            "--published", str(paths.published), "--pass-env-prefix", "FAKE_CLAUDE_"]


def meta(key: str, duration_class: str = "medium") -> VideoMeta:
    qs = tuple(Question(f"{key}-{j}", key, f"yt{key}", "Counting Problem", "Which?",
                        ("A. a", "B. b", "C. c", "D. d"), "A") for j in (1, 2, 3))
    return VideoMeta(key, f"yt{key}", f"https://youtu.be/yt{key}", "Knowledge", "x",
                     duration_class, qs)


def write_parquet(path: Path, keys: list[str], classes: dict[str, str] | None = None) -> None:
    rows = []
    for key in keys:
        for q in meta(key).questions:
            rows.append({"video_id": key, "duration": (classes or {}).get(key, "medium"),
                         "domain": "Knowledge", "sub_category": "x", "url": f"https://youtu.be/yt{key}",
                         "videoID": f"yt{key}", "question_id": q.question_id,
                         "task_type": q.task_type, "question": q.question,
                         "options": list(q.options), "answer": q.answer})
    pd.DataFrame(rows).to_parquet(path)


def seed_state(paths: Paths, repo: Path, tiny_clip: Path,
               keys: tuple[str, ...] = ("a1", "a2", "a3", "a4")) -> None:
    """A valid selection, split and prepared videos for ``keys`` (real ffmpeg, no network)."""
    videos = [meta(k) for k in keys]
    save_selection(paths.selection, videos, {k: 300.0 for k in keys}, {"zz": "wrong class"},
                   (270.0, 330.0), "medium")
    split = make_split(list(keys), 7, 0.5, {"range": [270.0, 330.0]})
    write_split(split, paths.split)
    settings = load_settings({"VIDEO_LENS_CACHE": str(paths.work / "c")})
    for v in videos:
        prepare_video(v, tiny_clip, paths.work / "prepared" / v.video_key, settings)


def commit_all(repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "state")


def test_select_then_split_end_to_end_with_fake_metadata(paths: Paths, repo: Path,
                                                         tmp_path: Path) -> None:
    keys = [f"{i:03d}" for i in range(12)]
    parquet = tmp_path / "meta.parquet"
    write_parquet(parquet, keys + ["900"], {"900": "long"})
    durations = {k: 300.0 for k in keys[:10]} | {keys[10]: 100.0}  # keys[11] is unknown
    code = main(["select", *common(paths, repo), "--metadata", str(parquet),
                 "--min-videos", "5", "--seed", "11"], extractor=lambda url: durations.get(
                     url.rsplit("yt", 1)[1]))
    assert code == 0
    videos, got_durations, excluded, rng = load_selection(paths.selection)
    assert sorted(v.video_key for v in videos) == keys[:10] and rng == (270.0, 330.0)
    assert excluded == {"010": "outside range", "011": "duration unknown", "900": "wrong class"}
    split = json.loads(paths.split.read_text())
    assert len(split["dev"]) + len(split["test"]) == 10
    assert not set(split["dev"]) & set(split["test"])
    assert main(["select", *common(paths, repo), "--metadata", str(parquet)],
                extractor=lambda url: 300.0) == 2  # the split is frozen: no re-selection


def test_run_refuses_without_a_freeze_record(paths: Paths, repo: Path, tiny_clip: Path,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["run", *common(paths, repo), "--hours", "0.01", "--claude", FAKE]) == 2
    assert "freeze" in capsys.readouterr().err.lower()
    assert not paths.results_jsonl.exists()


def test_freeze_records_commit_split_prompt_and_model(paths: Paths, repo: Path,
                                                      tiny_clip: Path) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 0
    freeze = json.loads(paths.freeze.read_text())
    assert freeze["git_commit"] == git(repo, "rev-parse", "HEAD")
    assert freeze["split_checksum"] == json.loads(paths.split.read_text())["checksum"]
    assert len(freeze["prompt_hash"]) == 64 and freeze["model"] == MODEL
    assert freeze["claude_version"].startswith("9.9.9") and "schedule_seed" in freeze
    assert freeze["max_hours"] == 5.0
    for key in ("selection_sha256", "published_sha256", "prepared_sha256", "whisper_model",
                "timeout_s", "effort"):
        assert key in freeze
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 2


def test_freeze_refuses_a_dirty_git_tree(paths: Paths, repo: Path, tiny_clip: Path,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    (repo / "code.py").write_text("x = 2\n")
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 2
    assert "uncommitted" in capsys.readouterr().err.lower()
    assert not paths.freeze.exists()


def frozen(paths: Paths, repo: Path, tiny_clip: Path) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 0
    commit_all(repo)  # freeze.json itself is committed after the freeze


@pytest.mark.parametrize("tamper", ["dirty_tree", "new_commit", "prompt", "split", "model"])
def test_run_refuses_a_dirty_tree_or_a_changed_commit_prompt_split_or_model(
    paths: Paths, repo: Path, tiny_clip: Path, tamper: str, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 0
    model = MODEL
    if tamper == "dirty_tree":
        (repo / "code.py").write_text("x = 3\n")
    elif tamper == "new_commit":
        (repo / "code.py").write_text("x = 4\n")
        commit_all(repo)
    elif tamper == "prompt":
        import benchmarks.vmme.scoring as scoring
        monkeypatch.setattr(scoring, "PROMPT_INSTRUCTION", scoring.PROMPT_INSTRUCTION + " Hurry.")
    elif tamper == "split":
        data = json.loads(paths.split.read_text())
        data["test"], data["dev"] = data["dev"], data["test"]
        paths.split.write_text(json.dumps(data))
    elif tamper == "model":
        model = "claude-opus-9"
    code = main(["run", *common(paths, repo), "--hours", "0.01", "--claude", FAKE,
                 "--model", model])
    assert code == 2 and not paths.results_jsonl.exists()
    assert capsys.readouterr().err.strip()


def test_pilot_refuses_the_test_split(paths: Paths, repo: Path, tiny_clip: Path,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    seed_state(paths, repo, tiny_clip)
    code = main(["pilot", *common(paths, repo), "--questions", "2", "--split", "test",
                 "--claude", FAKE])
    assert code == 2 and "dev" in capsys.readouterr().err


def test_pilot_runs_on_dev_questions_only(paths: Paths, repo: Path, tiny_clip: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    seed_state(paths, repo, tiny_clip)
    split = json.loads(paths.split.read_text())
    assert main(["pilot", *common(paths, repo), "--questions", "2", "--claude", FAKE,
                 "--model", MODEL, "--workers", "2"]) == 0
    rows = [json.loads(line) for line in (paths.results / "pilot" / "results.jsonl")
            .read_text().splitlines()]
    assert len(rows) == 8  # 2 questions x 4 arms
    assert {r["question_id"].split("-")[0] for r in rows} <= set(split["dev"])


def test_run_executes_after_a_valid_freeze_and_report_follows(
    paths: Paths, repo: Path, tiny_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "A")
    frozen(paths, repo, tiny_clip)
    assert main(["run", *common(paths, repo), "--hours", "0.05", "--workers", "2",
                 "--claude", FAKE, "--model", MODEL]) == 0
    rows = [json.loads(line) for line in paths.results_jsonl.read_text().splitlines()]
    test_videos = set(json.loads(paths.split.read_text())["test"])
    assert len(rows) == len(test_videos) * 3 * 4
    assert {r["question_id"].split("-")[0] for r in rows} == test_videos
    assert json.loads(paths.summary.read_text())["stopped_reason"] == "finished"
    assert main(["run", *common(paths, repo), "--hours", "0.05", "--claude", FAKE,
                 "--model", MODEL]) == 0  # resuming a finished run does nothing new
    assert len(paths.results_jsonl.read_text().splitlines()) == len(rows)
    assert main(["report", *common(paths, repo)]) == 0
    text = paths.report.read_text()
    assert "video_lens" in text and "PARTIAL" not in text and "git_commit" in text
    assert paths.csv.read_text().splitlines()[0].startswith("question_id,arm")


def test_report_command_marks_partial_runs(paths: Paths, repo: Path, tiny_clip: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "A")
    frozen(paths, repo, tiny_clip)
    assert main(["run", *common(paths, repo), "--hours", "0.05", "--claude", FAKE,
                 "--model", MODEL]) == 0
    lines = paths.results_jsonl.read_text().splitlines()
    paths.results_jsonl.write_text("\n".join(lines[: len(lines) // 2]) + "\n")  # an interrupted run
    paths.summary.unlink()
    assert main(["report", *common(paths, repo)]) == 0
    assert "PARTIAL" in paths.report.read_text()


def test_report_without_any_results_says_so(paths: Paths, repo: Path, tiny_clip: Path) -> None:
    frozen(paths, repo, tiny_clip)
    assert main(["report", *common(paths, repo)]) == 0
    text = paths.report.read_text()
    assert "PARTIAL" in text and "no usable results" in text.lower()


def test_unknown_command_is_an_error() -> None:
    with pytest.raises(SystemExit):
        main(["bogus"])


@pytest.mark.parametrize("tamper", ["selection", "prepared", "whisper", "timeout", "effort"])
def test_run_refuses_when_a_pinned_input_changes_after_the_freeze(
    paths: Paths, repo: Path, tiny_clip: Path, tamper: str, capsys: pytest.CaptureFixture[str]
) -> None:
    frozen(paths, repo, tiny_clip)
    extra: list[str] = []
    if tamper == "selection":
        data = json.loads(paths.selection.read_text())
        data["videos"][0]["questions"][0]["answer"] = "B"  # change an answer after the freeze
        paths.selection.write_text(json.dumps(data))
    elif tamper == "prepared":
        marker = next((paths.work / "prepared").glob("*/prepared.json"))
        record = json.loads(marker.read_text())
        record["k"] += 1
        marker.write_text(json.dumps(record))
    elif tamper == "whisper":
        extra = ["--whisper-model", "tiny"]
    elif tamper == "timeout":
        extra = ["--timeout", "60"]
    else:
        extra = ["--effort", "high"]
    code = main(["run", *common(paths, repo), "--claude", FAKE, "--model", MODEL, *extra])
    assert code == 2 and not paths.results_jsonl.exists()
    assert "differs from the freeze" in capsys.readouterr().err


def test_every_run_invocation_is_logged_and_the_budget_is_cumulative(
    paths: Paths, repo: Path, tiny_clip: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "A")
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL,
                 "--hours", "0.0001"]) == 0  # a 0.36 s budget
    commit_all(repo)
    assert main(["run", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 0
    first = [json.loads(line) for line in paths.history.read_text().splitlines()]
    assert len(first) == 1 and first[0]["stopped_reason"] in {"wall_clock", "finished"}
    assert main(["run", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) in {0, 2}
    if first[0]["elapsed_s"] >= 0.36:  # the budget is gone: the next invocation must refuse
        assert main(["run", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 2
        assert "budget" in capsys.readouterr().err


def test_select_can_cap_the_number_of_videos_with_a_recorded_seeded_sample(
    paths: Paths, repo: Path, tmp_path: Path
) -> None:
    keys = [f"{i:03d}" for i in range(20)]
    parquet = tmp_path / "meta.parquet"
    write_parquet(parquet, keys)
    code = main(["select", *common(paths, repo), "--metadata", str(parquet), "--min-videos", "5",
                 "--max-videos", "6", "--seed", "3"], extractor=lambda url: 300.0)
    assert code == 0
    videos, _d, excluded, _r = load_selection(paths.selection)
    assert len(videos) == 6
    assert sum(1 for reason in excluded.values() if reason == "not sampled (max-videos)") == 14
    split = json.loads(paths.split.read_text())
    assert len(split["dev"]) + len(split["test"]) == 6
    assert split["criteria"]["max_videos"] == 6
    again = tmp_path / "again"
    other = Paths(again / "res", again / "work", paths.published)
    main(["select", "--results-dir", str(other.results), "--work-dir", str(other.work),
          "--repo", str(repo), "--published", str(paths.published), "--metadata", str(parquet),
          "--min-videos", "5", "--max-videos", "6", "--seed", "3"], extractor=lambda url: 300.0)
    resampled = {v.video_key for v in load_selection(other.selection)[0]}
    assert resampled == {v.video_key for v in videos}


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGINT"])
def test_stop_signals_become_a_clean_keyboard_interrupt(sig: str) -> None:
    """kill (SIGTERM) and Ctrl+C (SIGINT, ignored by default in background jobs) must both reach
    the orchestrator's interrupt path, which terminates the running claude processes."""
    import os
    import signal
    import time

    from benchmarks.vmme.cli import install_stop_handlers

    previous = install_stop_handlers()
    try:
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), getattr(signal, sig))
            time.sleep(1.0)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


# ---- other datasets (MMVU) -------------------------------------------------------------------
MMVU_ROWS = [
    {"id": f"validation_{i}", "video": f"https://h/{i}.mp4", "question_type": "multiple-choice",
     "metadata": {"subject": "Art" if i % 2 else "Physics"}, "question": f"Q{i}?",
     "choices": {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}, "answer": "B"}
    for i in range(1, 9)
]


def test_other_datasets_get_their_own_folders(repo: Path) -> None:
    from benchmarks.vmme.cli import _parser, _paths
    legacy = _paths(_parser().parse_args(["select"]))
    mmvu = _paths(_parser().parse_args(["select", "--dataset", "mmvu"]))
    assert legacy.results.name == "stage1" and legacy.work.name == "work"
    assert mmvu.results.name == "mmvu" and mmvu.work.name == "mmvu"
    assert mmvu.results != legacy.results and mmvu.work != legacy.work
    assert mmvu.published.name == "published_mmvu.json"


def test_select_mmvu_writes_a_frozen_selection(repo: Path, tmp_path: Path) -> None:
    results, work = tmp_path / "res", tmp_path / "wk"
    argv = ["select", "--dataset", "mmvu", "--results-dir", str(results), "--work-dir", str(work),
            "--max-videos", "6", "--dev-fraction", "0.5", "--repo", str(repo)]
    assert main(argv, fetch_json=lambda url: MMVU_ROWS) == 0
    videos, _d, excluded, _r = load_selection(results / "selection.json")
    assert len(videos) == 6 and len(excluded) == 2
    assert all(v.questions[0].question_id == f"{v.video_key}-1" for v in videos)
    split = json.loads((results / "split.json").read_text())
    assert split["criteria"]["dataset"] == "yale-nlp/MMVU"
    assert main(argv, fetch_json=lambda url: MMVU_ROWS) == 2  # frozen: a second select is refused


def test_report_title_follows_the_dataset(repo: Path, tmp_path: Path) -> None:
    results, work = tmp_path / "res", tmp_path / "wk"
    base = ["--dataset", "mmvu", "--results-dir", str(results), "--work-dir", str(work),
            "--repo", str(repo)]
    main(["select", *base, "--max-videos", "4", "--dev-fraction", "0.5"],
         fetch_json=lambda url: MMVU_ROWS)
    assert main(["report", *base]) == 0
    text = (results / "report.md").read_text()
    assert text.startswith("# video-lens on yale-nlp/MMVU")
    assert "Video-MME" not in text.split("## Limitations")[1]


class _Bytes:
    def __init__(self, data: bytes) -> None:
        self.data, self.pos = data, 0

    def __enter__(self) -> _Bytes:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, n: int = -1) -> bytes:
        chunk = self.data[self.pos:] if n < 0 else self.data[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk


def test_fetch_mmvu_downloads_each_selected_video(repo: Path, tmp_path: Path,
                                                  tiny_clip: Path) -> None:
    results, work = tmp_path / "res", tmp_path / "wk"
    base = ["--dataset", "mmvu", "--results-dir", str(results), "--work-dir", str(work),
            "--repo", str(repo)]
    main(["select", *base, "--max-videos", "2", "--dev-fraction", "0.5"],
         fetch_json=lambda url: MMVU_ROWS)
    data = tiny_clip.read_bytes()
    assert main(["fetch", *base], url_opener=lambda url: _Bytes(data)) == 0
    fetched = json.loads((work / "fetched.json").read_text())
    assert len(fetched) == 2 and all(v["path"] and v["error"] is None for v in fetched.values())
    assert all(Path(v["path"]).name.startswith("mmvu_") for v in fetched.values())


def test_run_is_refused_when_the_isolation_check_finds_a_leak(
    paths: Paths, repo: Path, tiny_clip: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frozen(paths, repo, tiny_clip)

    def leaky(cmd: list[str], cwd: Path, timeout: int,
              env: tuple[str, ...] = ()) -> tuple[int, str, str]:
        token = next(p.read_text() for p in paths.results.glob("ZZ_CANARY_results.txt"))
        return 0, json.dumps({"type": "result", "is_error": False, "result": token}) + "\n", ""

    assert main(["run", *common(paths, repo), "--hours", "0.05", "--claude", FAKE,
                 "--model", MODEL], canary_execute=leaky) == 2
    assert "isolation leak" in capsys.readouterr().err
    assert not paths.results_jsonl.exists()


def test_the_isolation_check_is_recorded_in_the_run_history(
    paths: Paths, repo: Path, tiny_clip: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_ANSWER", "A")
    frozen(paths, repo, tiny_clip)
    assert main(["run", *common(paths, repo), "--hours", "0.05", "--claude", FAKE,
                 "--model", MODEL]) == 0
    entry = json.loads(paths.history.read_text().splitlines()[-1])
    assert entry["isolation_check"]["ok"] is True
    assert entry["isolation_check"]["arms"] == ["uniform_speech", "video_lens"]


def test_relative_folders_become_absolute_paths(monkeypatch: pytest.MonkeyPatch,
                                                tmp_path: Path) -> None:
    """A relative --work-dir must not be resolved against each run's temporary directory."""
    from benchmarks.vmme.cli import _parser, _paths
    monkeypatch.chdir(tmp_path)
    got = _paths(_parser().parse_args(["pilot", "--results-dir", "res/x", "--work-dir", "wk/y",
                                       "--published", "pub.json"]))
    assert got.results == tmp_path / "res" / "x" and got.work == tmp_path / "wk" / "y"
    assert got.published == tmp_path / "pub.json"
    assert got.results.is_absolute() and got.work.is_absolute()


def test_freeze_pins_the_video_lens_variant_and_run_requires_it(
        paths: Paths, repo: Path, tiny_clip: Path, capsys: pytest.CaptureFixture[str]) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    flags = ["--claude", FAKE, "--model", MODEL, "--video-lens-variant", "evidence"]
    assert main(["freeze", *common(paths, repo), *flags]) == 0
    freeze = json.loads(paths.freeze.read_text())
    assert freeze["video_lens_variant"] == "evidence"
    from benchmarks.vmme.scoring import prompt_hash
    assert freeze["prompt_hash"] == prompt_hash("evidence")
    commit_all(repo)
    # running without the flag must be refused: it would use a different prompt
    assert main(["run", *common(paths, repo), "--claude", FAKE, "--model", MODEL,
                 "--hours", "0.01"]) == 2
    assert "video_lens_variant" in capsys.readouterr().err


def test_freeze_without_the_flag_records_no_variant(paths: Paths, repo: Path,
                                                    tiny_clip: Path) -> None:
    seed_state(paths, repo, tiny_clip)
    commit_all(repo)
    assert main(["freeze", *common(paths, repo), "--claude", FAKE, "--model", MODEL]) == 0
    assert "video_lens_variant" not in json.loads(paths.freeze.read_text())
