"""Orchestration, cache invalidation and failure recovery without model inference."""
from pathlib import Path
import subprocess

import pytest

from src.common import ProtocolError, read_json, write_json
from src.pipeline import Pipeline, ensure_dataset, main


@pytest.fixture
def project(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/experiment.yaml").write_text("output_directory: outputs/test\n")
    (tmp_path / "src").mkdir()
    for name in ("pipeline.py", "common.py"):
        (tmp_path / "src" / name).write_text("synthetic source")
    (tmp_path / "input.txt").write_text("first")
    return tmp_path


def test_stage_reuses_only_unchanged_inputs_and_outputs(project):
    calls = []
    def run(args):
        calls.append(args)
        (project / "result.txt").write_text((project / "input.txt").read_text())
    pipeline = Pipeline(project, runner=run)
    def stage():
        pipeline.stage("test", "Test", ["test"], ["input.txt"], ["result.txt"])
    stage()
    stage()
    assert len(calls) == 1
    (project / "input.txt").write_text("changed input")
    stage()
    assert len(calls) == 2
    (project / "result.txt").write_text("corrupted output")
    stage()
    assert len(calls) == 3
    (project / "result.txt").unlink()
    stage()
    assert len(calls) == 4


def test_failure_is_not_cached_and_next_call_resumes(project):
    attempts = []
    def run(args):
        attempts.append(args)
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(1, args)
        (project / "result.txt").write_text("complete")
    pipeline = Pipeline(project, runner=run)
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.stage("test", "Test", ["test"], outputs=["result.txt"])
    record = project / "outputs/test/.pipeline/test.json"
    assert read_json(record)["status"] == "failed"
    pipeline.stage("test", "Test", ["test"], outputs=["result.txt"])
    assert read_json(record)["status"] == "complete"


def test_missing_stage_output_is_failure(project):
    pipeline = Pipeline(project, runner=lambda args: None)
    with pytest.raises(ProtocolError, match="wyników"):
        pipeline.stage("test", "Test", ["test"], outputs=["missing.txt"])


def test_subprocess_logs_and_failure_message(project):
    pipeline = Pipeline(project)
    with pytest.raises(ProtocolError, match=r"test\.log"):
        pipeline.stage("test", "Test", ["-c", "print('diagnostic detail', flush=True); raise SystemExit(3)"])
    assert "diagnostic detail" in (pipeline.output / ".pipeline/test.log").read_text()
    assert read_json(pipeline.output / ".pipeline/test.json")["status"] == "failed"


@pytest.mark.parametrize("action,expected", [
    ("run", ["prepare", "generate", "evaluate"]),
    ("prepare", ["prepare"]), ("evaluate", ["evaluate"]),
])
def test_cli_routes_and_preserves_output(monkeypatch, action, expected):
    calls = []
    class FakePipeline:
        def __init__(self, output):
            assert output == "other-output"
        def prepare(self):
            calls.append("prepare")
        def generate(self, benchmark=False):
            assert not benchmark
            calls.append("generate")
        def evaluate(self):
            calls.append("evaluate")
    monkeypatch.setattr("src.pipeline.Pipeline", FakePipeline)
    assert main([action, "--output", "other-output"]) == 0
    assert calls == expected


def test_cli_stops_before_generation_on_prepare_failure(monkeypatch):
    class FakePipeline:
        def __init__(self, output):
            pass
        def prepare(self):
            raise ProtocolError("blocked")
        def generate(self, **kwargs):
            pytest.fail("Must not generate after failed preparation")
    monkeypatch.setattr("src.pipeline.Pipeline", FakePipeline)
    assert main(["run"]) == 1
    with pytest.raises(SystemExit):
        main(["prepare", "--benchmark"])


def test_evaluate_is_cpu_only_and_uses_selected_directory(project):
    out = project / "custom"
    out.mkdir()
    write_json(out / "frozen_plan.json", {})
    (out / "generations.jsonl").write_text("synthetic")
    pipeline = Pipeline(project, output=out)
    stages = []
    pipeline.stage = lambda *args, **kwargs: stages.append(args)
    pipeline.evaluate()
    assert [s[0] for s in stages] == ["metrics", "analysis"]
    assert str(out / "generations.jsonl") in list(map(str, stages[0][2]))
    assert str(out / "frozen_plan.json") in list(map(str, stages[1][2]))
    (out / "generations.jsonl").unlink()
    with pytest.raises(ProtocolError, match="Brak generacji"):
        pipeline.evaluate()


def test_dataset_existing_wrong_revision_is_never_changed(project, monkeypatch):
    from src.prepare_data import OFFICIAL
    (project / "data/raw/aci-bench").mkdir(parents=True)
    monkeypatch.setattr(subprocess, "check_output", lambda args, **kw: OFFICIAL if "remote" in args else "b"*40)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Existing checkout must not be modified"))
    with pytest.raises(ProtocolError, match="Wersja"):
        ensure_dataset(project, "a"*40)


def test_generation_stage_tracks_all_task_files_and_passes_execute(project):
    pipeline = Pipeline(project)
    write_json(pipeline.output / "plan.json", {"tasks": [{"task_id": "one"}, {"task_id": "two"}]})
    stages = []
    pipeline.stage = lambda *args, **kwargs: stages.append(args)
    pipeline.generate(benchmark=True)
    assert [s[0] for s in stages] == ["benchmark", "generate"]
    assert "--execute" in stages[1][2]
    assert {Path(p).name for p in stages[1][4]} == {"generations.jsonl", "frozen_plan.json", "one.json", "two.json"}
