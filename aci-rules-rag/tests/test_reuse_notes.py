from copy import deepcopy

import pytest

from src.common import ProtocolError, digest, read_jsonl, write_json, write_jsonl
from src.generate_notes import execute
from src.reuse_notes import import_notes


def historical(tmp_path, plan):
    source = tmp_path / "history"
    old = deepcopy(plan)
    old["tasks"] = [t for t in old["tasks"] if t["variant"] in ("A", "B")]
    for task in old["tasks"]:
        task["variant"] = {"A": "A", "B": "C"}[task["variant"]]
    rows = [{**t, "status": "ok", "response": "Preserved clinical note", "run_id": "original"}
            for t in old["tasks"]]
    write_json(source / "plan.json", old)
    write_jsonl(source / "generations.jsonl", rows)
    write_json(source / "manifest.json", {
        "generations_sha256": digest((source / "generations.jsonl").read_bytes()),
        "plan_sha256": digest((source / "plan.json").read_bytes())})
    return source


def test_reuse_preserves_notes_and_generates_only_c(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    source = historical(tmp_path, plan)
    output = tmp_path / "run"
    assert import_notes(plan, source, output) == 18
    assert import_notes(plan, source, output) == 18
    calls = []
    def generate(prompt, seed):
        calls.append((prompt, seed))
        return "New C note", 3
    rows = execute(plan, generate, {}, output)
    assert len(calls) == 9
    assert all(r["response"] == "Preserved clinical note" for r in rows if r["variant"] in ("A", "B"))
    assert all(r["provenance"]["original_variant"] == "C" for r in rows if r["variant"] == "B")


def test_mismatched_prompt_rejected_before_writes(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    source = historical(tmp_path, plan)
    next(t for t in plan["tasks"] if t["variant"] == "B")["prompt"] += "changed"
    with pytest.raises(ProtocolError, match="prompt differs"):
        import_notes(plan, source, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_corrupted_snapshot_rejected(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    source = historical(tmp_path, plan)
    rows = read_jsonl(source / "generations.jsonl")
    rows[0]["response"] = "Changed"
    write_jsonl(source / "generations.jsonl", rows)
    with pytest.raises(ProtocolError, match="checksum"):
        import_notes(plan, source, tmp_path / "run")
