"""Import checked historical prompt-only and rules-RAG notes without inference."""
from pathlib import Path

from .common import ProtocolError, digest, read_json, read_jsonl, write_json, write_jsonl
from .generate_notes import check_plan, generator_settings


def import_notes(plan, source, output):
    source, output = Path(source), Path(output)
    original = read_json(source / "plan.json")
    manifest = read_json(source / "manifest.json")
    if digest((source / "generations.jsonl").read_bytes()) != manifest["generations_sha256"]:
        raise ProtocolError("Historical notes checksum mismatch")
    if digest((source / "plan.json").read_bytes()) != manifest["plan_sha256"]:
        raise ProtocolError("Historical plan checksum mismatch")
    if generator_settings(original["generator_config"]) != generator_settings(plan["generator_config"]):
        raise ProtocolError("Historical generator settings differ")
    if original["experiment_config"]["repository_commit"] != plan["experiment_config"]["repository_commit"]:
        raise ProtocolError("Historical dataset revision differs")
    key = lambda r: (r["split"], r["encounter_id"], r["variant"], r["seed"])
    old_tasks = {t["task_id"]: t for t in original["tasks"]}
    mapped = {}
    for row in read_jsonl(source / "generations.jsonl"):
        target_variant = {"A": "A", "C": "B"}.get(row["variant"])
        if target_variant is None:
            raise ProtocolError("Unexpected historical variant")
        if row["status"] != "ok" or row["prompt_hash"] != digest(row["prompt"]):
            raise ProtocolError("Invalid historical completion")
        task = old_tasks.get(row["task_id"])
        if task is None or any(row.get(k) != v for k, v in task.items()):
            raise ProtocolError("Historical completion differs from its frozen task")
        mapped_key = key({**row, "variant": target_variant})
        if mapped_key in mapped:
            raise ProtocolError("Duplicate historical completion")
        mapped[mapped_key] = row
    targets = [t for t in plan["tasks"] if t["variant"] in ("A", "B")]
    if set(mapped) != {key(t) for t in targets}:
        raise ProtocolError("Historical A/B coverage differs from current plan")
    imported = []
    for task in targets:
        old = mapped[key(task)]
        # Scores can vary numerically by embedding runtime; identical full prompts
        # and ordered rule IDs are the actual generator inputs.
        for field in ("prompt", "prompt_hash", "input_tokens", "retrieved_rules"):
            if old[field] != task[field]:
                raise ProtocolError(f"Historical {field} differs: {key(task)}")
        row = {**old, **task, "run_id": plan["experiment_config"]["run_id"],
               "protocol_version": 7,
               "provenance": {"kind": "historical_reuse", "original_run_id": old["run_id"],
                              "original_task_id": old["task_id"], "original_variant": old["variant"],
                              "original_protocol_version": old.get("protocol_version"),
                              "original_retrieval_scores": old["retrieval_scores"],
                              "source_generations_sha256": manifest["generations_sha256"]}}
        target = output / "tasks" / (task["task_id"] + ".json")
        if target.exists() and read_json(target) != row:
            raise ProtocolError("Existing task conflicts with historical import")
        imported.append((target, row))
    frozen = output / "frozen_plan.json"
    if frozen.exists():
        check_plan(read_json(frozen), plan)
    # Validate the entire import before writing any completed tasks.
    for target, row in imported:
        write_json(target, row)
    write_json(frozen, plan)
    write_json(output / "historical_import.json", {**manifest, "count": len(imported),
               "mapping": {"A": "A", "C": "B"}, "source": str(source)})
    rows = [read_json(output / "tasks" / (t["task_id"] + ".json")) for t in plan["tasks"]
            if (output / "tasks" / (t["task_id"] + ".json")).exists()]
    write_jsonl(output / "generations.jsonl", rows)
    return len(imported)
