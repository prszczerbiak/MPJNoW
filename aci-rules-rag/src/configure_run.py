"""Uzupełnia identyfikator przebiegu bez uruchamiania modeli."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import yaml

from .common import ProtocolError, atomic_write, config, read_json

DROPPED = ("code_version", "repository_commit", "rules_sha256", "model_revision", "embedding_model_revision")


def initialize(experiment_path, generator_path, data_manifest, rules_path):
    experiment = config(experiment_path)
    generator = config(generator_path)
    read_json(data_manifest)
    if not Path(rules_path).is_file():
        raise ProtocolError("Rules file is missing")
    for cfg in (experiment, generator):
        for key in DROPPED:
            cfg.pop(key, None)
    experiment["run_id"] = experiment.get("run_id") or datetime.now(timezone.utc).strftime("aci-%Y%m%dT%H%M%SZ")
    for path, cfg in ((experiment_path, experiment), (generator_path, generator)):
        atomic_write(path, yaml.safe_dump(cfg, sort_keys=False))
    return experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="configs/experiment.yaml")
    parser.add_argument("--generator", default="configs/generator.yaml")
    parser.add_argument("--manifest", default="data/manifests/data_manifest.json")
    parser.add_argument("--rules", default="rules/rules.jsonl")
    args = parser.parse_args()
    result = initialize(args.experiment, args.generator, args.manifest, args.rules)
    print(result["run_id"])


if __name__ == "__main__":
    main()
