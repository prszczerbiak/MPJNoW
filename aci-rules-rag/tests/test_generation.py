import re
import pytest
from src.common import ProtocolError, read_json
from src.generate_notes import execute, validate_config


def test_same_prompts_outside_rules(records, rules, retrieval, tokenizer, configs, planner):
    gen, exp = configs
    plan = planner(records, rules, retrieval, tokenizer, gen, exp)
    tasks = [t for t in plan["tasks"] if t["encounter_id"] == records[0]["encounter_id"]]
    stripped = {re.sub(r"<summarisation_rules>.*?</summarisation_rules>", "", t["prompt"], flags=re.S) for t in tasks}
    assert len(stripped) == 1
    assert {t["seed"] for t in tasks} == {17, 42, 2026}
    assert all(len(t["retrieved_rules"]) + len(t["retrieved_knowledge"]) == (0 if t["variant"] == "A" else 4) for t in tasks)
    assert plan == planner(records, rules, retrieval, tokenizer, gen, exp)
    assert len(plan["tasks"]) == 27
    assert {t["variant"] for t in plan["tasks"]} == {"A", "B", "C"}


def test_reference_never_enters_prompt(records, rules, retrieval, tokenizer, configs, planner):
    records[0]["reference_note"] = "SECRET_REFERENCE_SENTINEL"
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    assert not any("SECRET_REFERENCE_SENTINEL" in t["prompt"] for t in plan["tasks"])


def test_resume_completed_tasks(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    rows = execute(plan, lambda p, s: ("Generated note", 2), {}, tmp_path)
    assert len(rows) == 27
    assert {r["variant"] for r in rows} == {"A", "B", "C"}
    assert len(execute(plan, lambda p, s: pytest.fail("Do not repeat completed tasks"), {}, tmp_path)) == 27


def test_unknown_variant_is_rejected_before_generation(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    plan["tasks"][0]["variant"] = "unknown"
    with pytest.raises(ProtocolError, match="A/B/C"):
        execute(plan, lambda p, s: pytest.fail("Invalid plan must not run"), {}, tmp_path)


def test_joint_budget_exclusion(records, rules, retrieval, tokenizer, configs, planner):
    records[0]["transcript"] += " word" * 7200
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    assert plan["blocked"]
    assert len(plan["exclusions"]) == 1
    assert all(t["encounter_id"] != records[0]["encounter_id"] for t in plan["tasks"])


def test_infrastructure_retry_and_content_no_retry(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    calls = []
    def failing(prompt, seed):
        calls.append((prompt, seed))
        raise OSError("synthetic infrastructure failure")
    rows = execute(plan, failing, {"test": True}, tmp_path)
    assert len(calls) == 27*3
    assert sum(r["status"] == "technical_failure" for r in rows) == 27
    execute(plan, failing, {"test": True}, tmp_path)
    assert len(calls) == 81
    other = tmp_path / "refusal"
    calls.clear()
    def refusal(prompt, seed):
        calls.append(seed)
        return "I cannot answer.", 4
    execute(plan, refusal, {"test": True}, other)
    assert len(calls) == 27


def test_resume_after_environment_change(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    execute(plan, lambda p, s: ("", 0), {"environment": 1}, tmp_path)
    rows = execute(plan, lambda p, s: pytest.fail("Completed tasks must not run again"),
                   {"environment": 2}, tmp_path)
    assert len(rows) == len(plan["tasks"])
    plan["generator_config"]["temperature"] = .5
    with pytest.raises(ProtocolError, match="parameters"):
        execute(plan, lambda p, s: ("", 0), {"environment": 2}, tmp_path)


def test_config_requires_instruction_model(configs, planner):
    gen, exp = configs
    validate_config(gen, exp)
    gen["model_name"] = "Qwen/Qwen2.5-3B"
    with pytest.raises(ProtocolError):
        validate_config(gen, exp)


def test_exactly_twenty_five_percent_exclusion_allowed(records, rules, tokenizer, configs, planner):
    records = [{**records[0], "encounter_id": f"case-{i}"} for i in range(20)]
    retrieved = [{"encounter_id": r["encounter_id"], "rule_id": rule["rule_id"], "rank": j+1,
                  "selected": j < 4, "similarity_score": 1-j/100}
                 for r in records for j, rule in enumerate(rules)]
    for record in records[:5]:
        record["transcript"] += " x"*7200
    plan = planner(records, rules, retrieved, tokenizer, *configs)
    assert plan["exclusion_fraction"] == .25 and not plan["blocked"]
    records[5]["transcript"] += " x"*7200
    assert planner(records, rules, retrieved, tokenizer, *configs)["blocked"]


def test_unsorted_retrieval_rejected(records, rules, retrieval, tokenizer, configs, planner):
    retrieval[0]["similarity_score"] = -1
    with pytest.raises(ProtocolError, match="order"):
        planner(records, rules, retrieval, tokenizer, *configs)


def test_budget_can_be_exceeded_by_rules_only(records, rules, retrieval, tokenizer, configs, planner):
    gen, exp = configs
    initial = planner(records, rules, retrieval, tokenizer, gen, exp)
    a_count = next(t["input_tokens"] for t in initial["tasks"] if t["variant"] == "A")
    # A mieści się dokładnie w limicie, ale przekroczenie w B/C wyklucza całą konsultację.
    records[0]["transcript"] += " x" * (gen["max_prompt_tokens"]-a_count)
    plan = planner(records, rules, retrieval, tokenizer, gen, exp)
    assert plan["exclusions"][0]["input_tokens"]["A"] == gen["max_prompt_tokens"]
    assert plan["exclusions"][0]["input_tokens"]["B"] > gen["max_prompt_tokens"]


def test_partial_infrastructure_failure_reuses_input_and_seed(tmp_path, records, rules, retrieval, tokenizer, configs, planner):
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    task = next(t for t in plan["tasks"] if t["variant"] == "A")
    plan["tasks"] = [task]
    seen = []
    def one_failure(prompt, seed):
        seen.append((prompt, seed))
        if len(seen) == 1:
            raise RuntimeError("Transient synthetic failure")
        return "", 0
    rows = execute(plan, one_failure, {"synthetic": True}, tmp_path)
    assert len(seen) == 2 and seen[0] == seen[1]
    assert rows[0]["status"] == "ok" and rows[0]["response"] == ""
