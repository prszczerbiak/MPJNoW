"""Zaplanowana analiza sparowana na test1."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import permutation_test, ttest_1samp
from statsmodels.stats.multitest import multipletests

from .common import ProtocolError, atomic_write, read_json, write_json
from .compute_metrics import MEASURES, EVALUATION_METHOD

SEEDS = {17, 42, 2026}


def aggregate(frame, expected_tasks=None):
    if not set(frame.variant) <= {"A", "B", "C"}:
        raise ProtocolError("Only A/B/C variants are supported")
    if frame.empty or set(frame["split"]) != {"test1"}:
        raise ProtocolError("Primary analysis requires nonempty test1 data only")
    if frame["run_id"].nunique(dropna=False) != 1:
        raise ProtocolError("Never pool different runs")
    if "evaluation_method" not in frame or set(frame.evaluation_method) != {EVALUATION_METHOD}:
        raise ProtocolError("Only ROUGE section protocol v7 evaluations are supported; recompute metrics first")
    if "response_kind" not in frame or not set(frame.response_kind) <= {"note", "empty", "refusal", "technical_failure"}:
        raise ProtocolError("Missing or unknown response classification")
    if ((frame.status == "technical_failure") != (frame.response_kind == "technical_failure")).any():
        raise ProtocolError("Response classification conflicts with technical status")
    if frame.duplicated(["encounter_id", "variant", "seed"]).any() or frame["task_id"].duplicated().any():
        raise ProtocolError("Duplicate task or repetition")
    if expected_tasks is not None and set(frame["task_id"]) != {t["task_id"] for t in expected_tasks}:
        raise ProtocolError("Metrics must account for every scheduled task, including technical failures")
    if not set(frame["status"]) <= {"ok", "technical_failure"}:
        raise ProtocolError("Unknown task status")
    encounters = set(frame["encounter_id"])
    missing_rates = {}
    for variant in "ABC":
        sub = frame[frame.variant == variant]
        if set(sub.encounter_id) != encounters:
            raise ProtocolError("All variants must retain the same planned encounters")
        for _, group in sub.groupby("encounter_id"):
            valid = len(group) == 3 and set(group.seed) == SEEDS
            if not valid:
                raise ProtocolError("Missing or unexpected scheduled repetitions")
        missing_rates[variant] = float((sub.status != "ok").mean())
    if any(rate > 0.05 for rate in missing_rates.values()):
        raise ProtocolError(f"Technical missingness exceeds 5%; primary inference stopped: {missing_rates}")
    ok = frame[(frame.status == "ok") & (frame.response_kind == "note")]
    if ok[MEASURES].isna().any().any():
        raise ProtocolError("Successful responses require completed assessments")
    values = ok[MEASURES].to_numpy(dtype=float)
    if np.isinf(values).any() or np.any((values < 0) | (values > 1)):
        raise ProtocolError("Metrics outside [0,1]")
    # Braki techniczne pozostają w danych. Średnia wymaga kompletu trzech powtórzeń.
    complete = []
    incomplete = []
    for (eid, variant), group in frame.groupby(["encounter_id", "variant"]):
        if (group.status == "ok").all() and (group.response_kind == "note").all():
            complete.append({"encounter_id": eid, "variant": variant,
                             **{m: float(group[m].mean()) if group[m].notna().any() else None for m in MEASURES}})
        else:
            incomplete.append({"encounter_id": eid, "variant": variant,
                               "excluded_kinds": sorted(set(group.response_kind) - {"note"})})
    means = pd.DataFrame(complete, columns=["encounter_id", "variant", *MEASURES])
    macro = means.groupby("variant")[MEASURES].mean().reset_index()
    macro["n_consultations"] = macro.variant.map(means.groupby("variant").size())
    content = {v: {kind: {"count": int(((frame.variant == v) & (frame.response_kind == kind)).sum()),
                         "fraction": float((frame.loc[frame.variant == v, "response_kind"] == kind).mean())}
                   for kind in ("empty", "refusal")} for v in "ABC"}
    return means, macro, {"technical_missing_fraction": missing_rates, "incomplete_repetition_groups": incomplete,
                          "content_exclusions": content}


def paired_bootstrap(differences, n_resamples=10000, seed=20261021):
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ProtocolError("Bootstrap requires at least two finite consultation differences")
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, 1000):
        size = min(1000, n_resamples-start)
        means[start:start+size] = x[rng.integers(0, len(x), size=(size, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def paired_tests(means, n_resamples=99999, bootstrap_resamples=10000, seed=20261021):
    # PB1/PB3: przewaga R; PB2: niegorszość ROUGE-1 recall, margines 0.05.
    primary = means[means.variant.isin(list("ABC"))]
    table = primary.pivot(index="encounter_id", columns="variant", values="R").reindex(columns=list("ABC"))
    keep = table.notna().all(axis=1)
    excluded = table.index[~keep].tolist()
    table = table.loc[keep]
    if len(table) < 2:
        raise ProtocolError("Fewer than two complete paired consultations")
    results = []
    for comparator in ("A", "C"):
        differences = (table["B"] - table[comparator]).to_numpy(dtype=float)
        result = permutation_test((table["B"].to_numpy(), table[comparator].to_numpy()),
                                  lambda x, y, axis: np.mean(x-y, axis=axis),
                                  permutation_type="samples", alternative="greater", vectorized=True,
                                  n_resamples=n_resamples, batch=1000, rng=np.random.default_rng(seed))
        results.append({"question": "PB1" if comparator == "A" else "PB3",
                        "comparison": f"B-{comparator}", "metric": "R", "status": "ok",
                        "test": "paired_permutation_greater", "null_value": 0.0,
                        "mean_difference": float(differences.mean()),
                        "statistic": float(result.statistic), "p_raw": float(result.pvalue),
                        "n_consultations": len(table),
                        "bootstrap_percentile_95_ci": paired_bootstrap(differences, bootstrap_resamples, seed)})
    recall = primary.pivot(index="encounter_id", columns="variant", values="rouge1_recall").loc[table.index]
    differences = (recall["B"] - recall["A"]).to_numpy(dtype=float)
    if not np.isfinite(differences).all():
        raise ProtocolError("Nonfinite recall differences")
    # Do not substitute another test when the paired t-test has zero variance.
    constant = np.ptp(differences) == 0
    ni = None if constant else ttest_1samp(differences, popmean=-0.05, alternative="greater")
    results.insert(1, {"question": "PB2", "comparison": "B-A", "metric": "rouge1_recall",
                       "test": "paired_t_noninferiority", "null_value": -0.05,
                       "status": "undefined_zero_variance" if constant else "ok",
                       "mean_difference": float(differences.mean()), "n_consultations": len(table),
                       "statistic": None if constant else float(ni.statistic),
                       "p_raw": None if constant else float(ni.pvalue),
                       "bootstrap_percentile_95_ci": paired_bootstrap(differences, bootstrap_resamples, seed)})
    # Keep the predeclared family of three. An untestable PB2 occupies a conservative
    # p=1 slot in Holm only; its reported raw/adjusted p remain null (not a replacement test).
    reject, adjusted, _, _ = multipletests([r["p_raw"] if r["p_raw"] is not None else 1.0 for r in results],
                                          alpha=0.05, method="holm")
    for row, p, rejected in zip(results, adjusted, reject):
        row.update(p_holm=float(p) if row["p_raw"] is not None else None, reject_holm=bool(rejected))
    descriptive = []
    for metric in MEASURES:
        if metric not in primary:
            continue
        scores = primary.pivot(index="encounter_id", columns="variant", values=metric).loc[table.index]
        for comparator in ("A", "C"):
            delta = (scores["B"] - scores[comparator]).to_numpy(dtype=float)
            descriptive.append({"comparison": f"B-{comparator}", "metric": metric,
                                "mean_difference": float(delta.mean()), "n_consultations": len(delta),
                                "bootstrap_percentile_95_ci": paired_bootstrap(delta, bootstrap_resamples, seed)})
    return {"tests": results, "paired_encounters": table.index.tolist(), "unpaired_encounters": excluded,
            "descriptive_comparisons": descriptive,
            "permutation_resamples": n_resamples, "bootstrap_resamples": bootstrap_resamples,
            "resampling_seed": seed, "alpha": 0.05, "bootstrap_unit": "consultation",
            "holm_family_size": 3, "holm_undefined_policy": "p=1 placeholder only for family correction; undefined test remains null",
            "bootstrap_interval": "two-sided percentile 95%, descriptive and not multiplicity-adjusted"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="outputs/report-v7/metrics.csv")
    parser.add_argument("--plan", default="outputs/report-v7/frozen_plan.json")
    parser.add_argument("--output", default="outputs/report-v7")
    args = parser.parse_args()
    plan = read_json(args.plan)
    if plan["blocked"]:
        raise ProtocolError("Primary inference blocked by prompt exclusions")
    frame = pd.read_csv(args.metrics)
    expected_method = EVALUATION_METHOD
    methods = set(frame.evaluation_method) if "evaluation_method" in frame else set()
    if methods != {expected_method}:
        raise ProtocolError("Explicit analysis mode must match assessment provenance")
    means, macro, audit = aggregate(frame, plan["tasks"])
    from pathlib import Path
    output = Path(args.output)
    means["evaluation_method"] = expected_method
    macro["evaluation_method"] = expected_method
    audit["evaluation_method"] = expected_method
    write_json(output / "missingness.json", audit)
    atomic_write(output / "consultation_means.csv", means.to_csv(index=False))
    atomic_write(output / "macro_means.csv", macro.to_csv(index=False))
    exp = plan["experiment_config"]
    statistics = paired_tests(means, n_resamples=exp["permutation_resamples"],
                              bootstrap_resamples=exp["bootstrap_resamples"], seed=exp["resampling_seed"])
    statistics.update(evaluation_method=expected_method, inference_scope="reference_text_overlap")
    write_json(output / "statistics.json", statistics)


if __name__ == "__main__":
    main()
