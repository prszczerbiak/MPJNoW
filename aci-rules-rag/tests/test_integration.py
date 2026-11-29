"""Test integracyjny na danych syntetycznych, bez pobierania wag i wywołań API."""
import csv
from src.prepare_data import load_csv, validate_records
from src.retrieve_rules import rank_rules, windows
from src.generate_notes import execute
from src.compute_metrics import compute, EVALUATION_METHOD
from src.aggregate_results import aggregate, paired_tests
from src.common import read_json


def test_synthetic_end_to_end(tmp_path, rules, tokenizer, configs, planner):
    csv_path = tmp_path / "source.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "encounter_id", "dialogue", "note"])
        for i in range(3):
            writer.writerow(["synthetic", f"synthetic-{i}", f"[doctor] Visit {i}.\n[patient] I have a cough.", f"Unused reference {i}"])
    rows = load_csv(csv_path, "test1")
    assert not validate_records(rows, {"test1": 3})["duplicate_texts"]
    retrieved = []
    for row in rows:
        chunks = windows(row["transcript"], tokenizer)
        retrieved.extend(rank_rules(row["encounter_id"], rules, [[1, 0]]*60, chunks, [[1, 0]]*len(chunks)))
    plan = planner(rows, rules, retrieved, tokenizer, *configs)
    generated = execute(plan, lambda prompt, seed: ("History\nThe patient has a cough.", 8),
                        {"environment": "synthetic_cpu_only"}, tmp_path / "outputs")
    references = [{"encounter_id": r["encounter_id"], "split": "test1",
                   "reference_note": "History\nThe patient has a cough."} for r in rows]
    frame = compute(generated, references)
    means, macro, _ = aggregate(frame, plan["tasks"])
    assert len(frame) == 27 and len(means) == 9
    assert macro[macro.variant.isin(list("ABC"))].rougeL_f1.eq(1).all()
    statistics = paired_tests(means, n_resamples=99, bootstrap_resamples=100)
    assert all(t["p_raw"] == 1 for t in statistics["tests"] if t["question"] != "PB2")
    # Oba polecenia CLI działają bez plików anotacji i bez modelu.
    from src.common import write_json, write_jsonl
    import subprocess
    import sys
    write_jsonl(tmp_path / "references.jsonl", references)
    subprocess.run([sys.executable, "-m", "src.compute_metrics", "--generations",
                    str(tmp_path / "outputs/generations.jsonl"), "--references", str(tmp_path / "references.jsonl"),
                    "--output", str(tmp_path / "metrics.csv")], check=True)
    plan["experiment_config"].update(permutation_resamples=99, bootstrap_resamples=100)
    write_json(tmp_path / "plan.json", plan)
    subprocess.run([sys.executable, "-m", "src.aggregate_results", "--metrics", str(tmp_path / "metrics.csv"),
                    "--plan", str(tmp_path / "plan.json"), "--output", str(tmp_path / "analysis")], check=True)
    assert read_json(tmp_path / "analysis/statistics.json")["evaluation_method"] == EVALUATION_METHOD


def test_dependency_integration():
    import torch
    import accelerate  # noqa: F401
    import sentence_transformers  # noqa: F401
    import transformers  # noqa: F401
    from transformers import Qwen2Config, Qwen2ForCausalLM
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                        num_hidden_layers=1, num_attention_heads=2,
                                        num_key_value_heads=2, max_position_embeddings=32))
    model.eval()
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([[1, 2, 3]]))
    assert output.logits.shape == (1, 3, 32)
