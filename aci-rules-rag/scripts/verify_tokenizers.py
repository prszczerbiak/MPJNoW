"""Sprawdza długość reguł bez pobierania wag."""
import argparse
from pathlib import Path
import sys
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.build_index import validate_rules
from src.common import config, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    gen = config(ROOT / "configs/generator.yaml")
    retrieval = config(ROOT / "configs/retrieval.yaml")
    generator_tokenizer = AutoTokenizer.from_pretrained(gen["tokenizer_name"])
    encoder_tokenizer = AutoTokenizer.from_pretrained(retrieval["embedding_model"])
    lengths = validate_rules(read_jsonl(ROOT / "rules/rules.jsonl"), generator_tokenizer, encoder_tokenizer)
    write_json(ROOT / "data/manifests/rule_token_validation.json",
               {"generator_tokenizer": gen["tokenizer_name"], "encoder": retrieval["embedding_model"],
                "special_tokens_included": False, "rule_counts": lengths})


if __name__ == "__main__":
    main()
