import pytest
from src.common import ProtocolError
from src.compute_metrics import compute, metrics, MEASURES, EVALUATION_METHOD


def generation(**changes):
    return {"task_id": "t1", "encounter_id": "e1", "split": "test1", "run_id": "test",
            "variant": "A", "protocol_version": 7, "seed": 17, "status": "ok", "response": "The patient has a cough.", **changes}


def reference(**changes):
    return {"encounter_id": "e1", "split": "test1", "reference_note": "The patient has a cough.", **changes}


def test_exact_match_and_empty_response():
    assert all(v == 1 for v in metrics("The patient has a cough.", "The patient has a cough.").values())
    assert all(v == 0 for v in metrics("The patient has a cough.", "").values())
    assert all(v == 0 for v in metrics("cough fever", "ankle fracture").values())


def test_precision_recall_direction_and_stemming():
    score = metrics("cough fever headache", "cough fever")
    assert score["rouge1_precision"] == 1
    assert score["rouge1_recall"] == pytest.approx(2/3)
    assert score["rouge1_f1"] == pytest.approx(.8)
    assert metrics("patient coughs", "patients coughing")["rouge1_f1"] == 1


def test_reference_join_uses_id_and_split():
    frame = compute([generation()], [reference(encounter_id="other", reference_note="ankle fracture"), reference()])
    assert frame.rougeL_f1.item() == 1
    assert frame.evaluation_method.item() == EVALUATION_METHOD
    with pytest.raises(ProtocolError, match="Missing reference"):
        compute([generation()], [reference(split="train")])


def test_failure_and_blank_are_distinct_exclusions():
    frame = compute([generation(response=""), generation(task_id="t2", status="technical_failure")], [reference()])
    assert frame.loc[0, MEASURES].isna().all()
    assert frame.loc[0, "response_kind"] == "empty"
    assert frame.loc[1, "response_kind"] == "technical_failure"
    assert frame.loc[1, MEASURES].isna().all()


def test_unknown_variant_is_rejected():
    with pytest.raises(ProtocolError, match="A/B/C"):
        compute([generation(variant="unknown")], [reference()])


def test_missing_empty_and_duplicate_references():
    with pytest.raises(ProtocolError, match="Missing reference"):
        compute([generation()], [])
    with pytest.raises(ProtocolError, match="nonempty"):
        compute([generation()], [reference(reference_note=" ")])
    with pytest.raises(ProtocolError, match="Duplicate reference"):
        compute([generation()], [reference(), reference()])
    with pytest.raises(ProtocolError, match="Duplicate task"):
        compute([generation(), generation()], [reference()])
