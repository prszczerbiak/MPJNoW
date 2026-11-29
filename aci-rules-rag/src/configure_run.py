"""Uzupełnia identyfikator przebiegu i wersje danych oraz modelu."""
import argparse
from datetime import datetime, timezone
import yaml

from .common import atomic_write, config, read_json


def initialize(experiment_path, generator_path, data_manifest):
    experiment = config(experiment_path)
    generator = config(generator_path)
    manifest = read_json(data_manifest)
    experiment["run_id"] = experiment.get("run_id") or datetime.now(timezone.utc).strftime("aci-%Y%m%dT%H%M%SZ")
    experiment["repository_commit"] = manifest["repository_commit"]
    if generator["model_revision"] is None:
        from huggingface_hub import HfApi
        api = HfApi()
        generator["model_revision"] = api.model_info(generator["model_name"]).sha
    for path, cfg in ((experiment_path, experiment), (generator_path, generator)):
        atomic_write(path, yaml.safe_dump(cfg, sort_keys=False))
    return experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="configs/experiment.yaml")
    parser.add_argument("--generator", default="configs/generator.yaml")
    parser.add_argument("--manifest", default="data/manifests/data_manifest.json")
    args = parser.parse_args()
    result = initialize(args.experiment, args.generator, args.manifest)
    print(result["run_id"])


if __name__ == "__main__":
    main()
