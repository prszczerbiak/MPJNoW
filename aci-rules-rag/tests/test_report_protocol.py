"""Regression tests for the methods in report sections 3 and 4."""
import numpy as np
import pytest
from scipy.stats import ttest_1samp
from rouge_score import rouge_scorer

from src.common import ProtocolError, digest
from src.compute_metrics import metrics, compute, MEASURES
from src.note_sections import split_sections, response_kind
from src.generate_notes import plan_tasks, check_plan
from src.build_knowledge import page_passages
from src.fetch_knowledge import fetch
from src.aggregate_results import aggregate, paired_tests
from test_metrics import generation, reference
from test_statistics import example_means, synthetic_frame


def test_weighted_sections_and_R_against_independent_rouge():
    ref = "History: cough fever fatigue headache\nExamination: clear lungs"
    out = "HISTORY OF PRESENT ILLNESS: cough fever\nPHYSICAL EXAM: clear lungs"
    scores = metrics(ref, out)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    a = scorer.score("cough fever fatigue headache", "cough fever")
    b = scorer.score("clear lungs", "clear lungs")
    for name in a:
        assert scores[name + "_f1"] == pytest.approx((4*a[name].fmeasure + 2*b[name].fmeasure)/6)
    assert scores["R"] == pytest.approx(sum(scores[n + "_f1"] for n in a)/3)
    assert scores["rouge1_recall"] == pytest.approx(4/6)
    # Correct words in the wrong section must not receive whole-note credit.
    swapped = metrics(ref, "History: clear lungs\nExamination: cough fever fatigue headache")
    assert swapped["R"] == 0


def test_special_tokens_placeholders_repeated_aliases_and_missing_sections():
    ref = "CHIEF COMPLAINT\ncough\nHPI: fever\nRESULTS\nNot mentioned in the transcript."
    out = "<|im_start|>\n## History:\ncough fever\n**Results:** Not mentioned in the transcript.<|im_end|>"
    assert metrics(ref, out)["R"] == 1
    assert split_sections(ref)[0]["history"] == "cough fever"
    assert metrics("History: cough fever\nResults: normal glucose", "History: cough fever")["R"] == .5
    assert split_sections("Unheaded clinical facts.")[0]["history"] == "unheaded clinical facts."


def test_refusals_and_empty_are_excluded_but_partial_notes_are_scored():
    assert response_kind("<|im_end|> \n") == "empty"
    assert response_kind("I cannot provide a clinical note.") == "refusal"
    assert response_kind("I cannot give advice.\nHistory: patient has a cough") == "note"
    assert response_kind("History: Not mentioned in the transcript.") == "note"
    frame = compute([generation(response="I cannot provide a clinical note.")], [reference()])
    assert frame.response_kind.item() == "refusal"
    assert frame[MEASURES].isna().all().all()


def test_unsupported_protocol_version_rejected():
    with pytest.raises(ProtocolError, match="v7"):
        compute([generation(protocol_version=6)], [reference()])


def test_variants_retrieve_different_corpora(records, rules, retrieval, tokenizer, configs, planner):
    # Reverse the ranking to check that B follows the retrieved order.
    for row in retrieval:
        row["rank"] = 61-row["rank"]
        row["similarity_score"] = 1-row["rank"]/100
        row["selected"] = row["rank"] <= 4
    plan = planner(records, rules, retrieval, tokenizer, *configs)
    for task in plan["tasks"]:
        if task["variant"] == "B":
            assert task["retrieved_rules"] == ["S48", "S47", "S46", "S45"]
            assert "Synthetic textbook" not in task["prompt"]
        elif task["variant"] == "C":
            assert task["retrieved_rules"] == []
            assert len(task["retrieved_knowledge"]) == 4
            assert "Synthetic textbook" in task["prompt"]
    with pytest.raises(ProtocolError, match="textbook"):
        plan_tasks(records, rules, retrieval, tokenizer, *configs)
    from copy import deepcopy
    changed = deepcopy(plan)
    changed["knowledge_fingerprint"] = "changed"
    with pytest.raises(ProtocolError, match="parameters"):
        check_plan(plan, changed)


def test_knowledge_page_windows_are_bounded_and_traceable(tokenizer):
    rows = page_passages(["cover", " ".join(f"word{i}" for i in range(400)), "appendix"], tokenizer, 2, 2)
    assert len(rows) == 4
    assert {r["page"] for r in rows} == {2}
    assert all(len(r["input_ids"]) <= 128 for r in rows)
    assert rows[1]["start_token"] == 96
    assert rows[1]["text"].startswith("word96 ")
    assert rows[-1]["end_token"] == 400


def test_knowledge_only_budget_overflow_excludes_all_variants(records, rules, retrieval, tokenizer, configs, knowledge):
    from conftest import knowledge_ranking
    knowledge[0]["text"] = "textbook " * 7200
    plan = plan_tasks(records, rules, retrieval, tokenizer, *configs,
                      knowledge, knowledge_ranking(records, knowledge))
    assert plan["blocked"] and not plan["tasks"]
    for excluded in plan["exclusions"]:
        assert excluded["input_tokens"]["C"] > 7168
        assert excluded["input_tokens"]["B"] < 7168


def test_fetch_keeps_source_and_detects_changed_bytes(tmp_path):
    path = tmp_path / "book.pdf"
    path.write_bytes(b"%PDF-test")
    source = {"path": str(path), "sha256": digest(path.read_bytes())}
    assert fetch(source) == path
    path.write_bytes(b"modified")
    with pytest.raises(ProtocolError, match="SHA-256"):
        fetch(source)


def test_noninferiority_matches_scipy():
    means = example_means()
    results = paired_tests(means, n_resamples=99, bootstrap_resamples=100)
    ni = results["tests"][1]
    delta = (means[means.variant == "B"].rouge1_recall.to_numpy()
             - means[means.variant == "A"].rouge1_recall.to_numpy())
    expected = ttest_1samp(delta, -.05, alternative="greater")
    assert ni["statistic"] == expected.statistic and ni["p_raw"] == expected.pvalue
    assert [r["question"] for r in results["tests"]] == ["PB1", "PB2", "PB3"]
    assert results["holm_family_size"] == 3


def test_content_exclusions_are_not_technical_failures_or_two_seed_means():
    frame = synthetic_frame()
    frame.loc[0, "response_kind"] = "empty"
    frame.loc[0, MEASURES] = np.nan
    means, _, audit = aggregate(frame)
    assert audit["technical_missing_fraction"]["A"] == 0
    assert audit["content_exclusions"]["A"]["empty"]["count"] == 1
    assert not ((means.encounter_id == "0") & (means.variant == "A")).any()
    frame["response_kind"] = "refusal"
    frame[MEASURES] = np.nan
    means, _, audit = aggregate(frame)
    assert means.empty
    with pytest.raises(ProtocolError, match="Fewer than two"):
        paired_tests(means)
