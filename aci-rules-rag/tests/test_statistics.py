import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests
from scipy.stats import permutation_test
from src.aggregate_results import aggregate, paired_bootstrap, paired_tests
from src.common import ProtocolError
from src.compute_metrics import MEASURES, EVALUATION_METHOD


def example_means():
    return pd.DataFrame([{"encounter_id": str(i), "variant": v,
                          "R": .3 + .02*i + (.08 if v == "B" else 0),
                          "rouge1_recall": .4 + (.01*i if v == "B" else 0)}
                         for i in range(8) for v in "ABC"])


def test_prespecified_tests_and_holm():
    means = example_means()
    result = paired_tests(means, n_resamples=999, bootstrap_resamples=200)
    tests = result["tests"]
    assert len(tests) == 3
    expected = multipletests([t["p_raw"] for t in tests], method="holm")[1]
    assert np.allclose([t["p_holm"] for t in tests], expected)
    a = means[means.variant == "A"].R.to_numpy()
    c = means[means.variant == "B"].R.to_numpy()
    reference = permutation_test((c, a), lambda x, y, axis: np.mean(x-y, axis=axis),
                                 permutation_type="samples", alternative="greater", n_resamples=999,
                                 rng=np.random.default_rng(20261021))
    assert tests[0]["p_raw"] == reference.pvalue
    assert all(t["comparison"] in ("B-A", "B-C") for t in tests)


def test_bootstrap_reproducible():
    assert paired_bootstrap([0, 1, 2], 200) == paired_bootstrap([0, 1, 2], 200)
    assert paired_bootstrap([2, 2, 2], 200) == [2, 2]


def synthetic_frame():
    return pd.DataFrame([{"task_id": f"{i}-{v}-{s}", "run_id": "test", "environment_id": "cpu-test",
                          "encounter_id": str(i), "variant": v, "seed": s, "split": "test1", "status": "ok",
                          "evaluation_method": EVALUATION_METHOD, "response_kind": "note", **{m: float(i) for m in MEASURES}}
                         for i in range(2) for v in "ABC" for s in [17, 42, 2026]])


def test_two_level_macro_average():
    frame = synthetic_frame()
    means, macro, audit = aggregate(frame)
    assert len(means) == 6
    assert (macro.rougeL_f1 == .5).all()
    assert (macro.n_consultations == 2).all()
    assert audit["technical_missing_fraction"]["C"] == 0


def test_unknown_variant_is_rejected():
    frame = synthetic_frame()
    frame.loc[0, "variant"] = "unknown"
    with pytest.raises(ProtocolError, match="A/B/C"):
        aggregate(frame)


@pytest.mark.parametrize("method", ["unsupported", None])
def test_other_assessment_methods_are_rejected(method):
    frame = synthetic_frame()
    frame["evaluation_method"] = method
    with pytest.raises(ProtocolError, match="Only ROUGE"):
        aggregate(frame)


def test_explicit_rouge_assessments_are_accepted():
    frame = synthetic_frame()
    frame["evaluation_method"] = EVALUATION_METHOD
    means, _, _ = aggregate(frame)
    assert len(means) == 6


def test_missingness_and_run_guards():
    frame = synthetic_frame()
    frame.loc[frame.variant == "C", ["status", "response_kind"]] = "technical_failure"
    with pytest.raises(ProtocolError, match="5%"):
        aggregate(frame)
    frame = synthetic_frame()
    frame.loc[0, "environment_id"] = "other"
    aggregate(frame)
    frame.loc[0, "run_id"] = "other"
    with pytest.raises(ProtocolError, match="runs"):
        aggregate(frame)


def test_unexpected_seed_rejected():
    frame = synthetic_frame()
    frame.loc[frame.seed == 17, "seed"] = 18
    with pytest.raises(ProtocolError, match="repetitions"):
        aggregate(frame)


def test_seed_means_then_consultation_means():
    frame = synthetic_frame()
    mask = (frame.encounter_id == "0") & (frame.variant == "A")
    frame.loc[mask, "rougeL_f1"] = [0, 0, .9]
    frame.loc[(frame.encounter_id == "1") & (frame.variant == "A"), "rougeL_f1"] = .9
    means, macro, _ = aggregate(frame)
    assert means[(means.encounter_id == "0") & (means.variant == "A")].rougeL_f1.item() == pytest.approx(.3)
    assert macro[macro.variant == "A"].rougeL_f1.item() == pytest.approx(.6)


def test_small_technical_missingness_does_not_average_two_seeds():
    base = synthetic_frame()
    frames = []
    for i in range(10):
        part = base.copy()
        part.encounter_id = part.encounter_id.map(lambda eid: str(2*i+int(eid)))
        part.task_id = part.task_id.map(lambda tid: f"{i}-{tid}")
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    mask = (frame.encounter_id == "0") & (frame.variant == "C") & (frame.seed == 17)
    frame.loc[mask, ["status", "response_kind"]] = "technical_failure"
    means, macro, audit = aggregate(frame)
    assert not ((means.encounter_id == "0") & (means.variant == "C")).any()
    assert audit["technical_missing_fraction"]["C"] == pytest.approx(1/60)
    assert macro[macro.variant == "C"].n_consultations.item() == 19


def test_scheduled_task_accounting():
    frame = synthetic_frame()
    with pytest.raises(ProtocolError, match="every scheduled"):
        aggregate(frame, [{"task_id": "missing"}])


def test_identical_scores_have_no_evidence_of_improvement():
    means = example_means()
    means[["R", "rouge1_recall"]] = .5
    result = paired_tests(means, n_resamples=99, bootstrap_resamples=100)
    assert all(t["p_raw"] == 1 and t["bootstrap_percentile_95_ci"] == [0, 0] for t in result["tests"] if t["question"] != "PB2")
    assert result["tests"][1]["status"] == "undefined_zero_variance"
    assert result["tests"][1]["p_raw"] is None
