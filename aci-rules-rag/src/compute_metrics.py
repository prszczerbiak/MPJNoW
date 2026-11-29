"""Porównuje wygenerowane notatki z referencjami ACI-Bench za pomocą ROUGE."""
import argparse
import pandas as pd
from rouge_score import rouge_scorer

from .common import ProtocolError, atomic_write, read_jsonl
from .note_sections import SECTIONS, split_sections, response_kind

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")
MEASURES = [f"{name}_{part}" for name in ROUGE_TYPES for part in ("precision", "recall", "f1")]
MEASURES += ["R"]
EVALUATION_METHOD = "section_rouge_v7"


def metrics(reference, response, scorer=None):
    if not isinstance(reference, str) or not reference.strip():
        raise ProtocolError("Reference note must be nonempty")
    if not isinstance(response, str):
        raise ProtocolError("Response must be text")
    scorer = scorer or rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    refs, _ = split_sections(reference)
    responses, _ = split_sections(response)
    # Reference token lengths fix weights across A/B/C and cannot be inflated by generation.
    lengths = {s: len(scorer._tokenizer.tokenize(refs[s])) for s in SECTIONS}
    total = sum(lengths.values())
    if not total:
        raise ProtocolError("Reference has no scoreable section content")
    result = {m: 0.0 for m in MEASURES}
    for section in SECTIONS:
        scores = scorer.score(refs[section], responses[section])
        for name, score in scores.items():
            for part, attr in (("precision", "precision"), ("recall", "recall"), ("f1", "fmeasure")):
                result[f"{name}_{part}"] += lengths[section] / total * float(getattr(score, attr))
    result["R"] = sum(result[f"{name}_f1"] for name in ROUGE_TYPES) / 3
    return result


def compute(generations, references):
    """Łączy po split/encounter_id; referencje nie są wejściem generatora."""
    by_id = {}
    for reference in references:
        key = (reference["split"], reference["encounter_id"])
        if key in by_id:
            raise ProtocolError(f"Duplicate reference: {key}")
        by_id[key] = reference["reference_note"]
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    rows = []
    seen = set()
    for row in generations:
        if row["split"] != "test1":
            continue
        if row.get("protocol_version") != 7 or row["variant"] not in ("A", "B", "C"):
            raise ProtocolError("Generations must use protocol v7 and A/B/C variants")
        if row["task_id"] in seen:
            raise ProtocolError(f"Duplicate task: {row['task_id']}")
        seen.add(row["task_id"])
        if row["status"] not in ("ok", "technical_failure"):
            raise ProtocolError(f"Unknown task status: {row['status']}")
        base = {k: row[k] for k in ("run_id", "task_id", "encounter_id", "variant", "seed", "split", "status")}
        base.update(evaluation_method=EVALUATION_METHOD, response_kind="technical_failure",
                    **{m: None for m in MEASURES})
        if row["status"] == "ok":
            if not isinstance(row.get("response"), str):
                raise ProtocolError("Response must be text")
            key = (row["split"], row["encounter_id"])
            if key not in by_id:
                raise ProtocolError(f"Missing reference: {key}")
            # Validate the reference even if this response is excluded.
            metrics(by_id[key], "", scorer)
            kind = response_kind(row["response"])
            base["response_kind"] = kind
            if kind == "note":
                base.update(metrics(by_id[key], row["response"], scorer))
        rows.append(base)
    if not rows:
        raise ProtocolError("No test1 generations to evaluate")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", default="outputs/report-v7/generations.jsonl")
    parser.add_argument("--references", default="data/processed/references.jsonl")
    parser.add_argument("--output", default="outputs/report-v7/metrics.csv")
    args = parser.parse_args()
    frame = compute(read_jsonl(args.generations), read_jsonl(args.references))
    atomic_write(args.output, frame.to_csv(index=False))
    print(f"ROUGE: {len(frame)} tasks -> {args.output}")


if __name__ == "__main__":
    main()
