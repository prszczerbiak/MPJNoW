"""Sprawdzenie uzupełniania konfiguracji bez dostępu do sieci i modeli."""
import yaml

from src.common import config, write_json
from src.configure_run import initialize


def test_initialize_can_repeat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment = tmp_path / "experiment.yaml"
    generator = tmp_path / "generator.yaml"
    manifest = tmp_path / "data.json"
    rules = tmp_path / "rules.jsonl"
    experiment.write_text(yaml.safe_dump({
        "run_id": None, "output_directory": "outputs", "repository_commit": "c" * 40,
        "rules_sha256": "abc", "code_version": "sha256:old"}), encoding="utf-8")
    generator.write_text(yaml.safe_dump({"model_name": "generator", "model_revision": "a" * 40}), encoding="utf-8")
    write_json(manifest, {"repository_commit": "c" * 40, "consultations_sha256": "def"})
    rules.write_text("synthetic rules", encoding="utf-8")
    result = initialize(experiment, generator, manifest, rules)
    assert result["run_id"].startswith("aci-")
    assert "code_version" not in result and "rules_sha256" not in result and "repository_commit" not in result
    assert "model_revision" not in config(generator)
    write_json(tmp_path / "outputs/frozen_plan.json", {"previous": True})
    assert initialize(experiment, generator, manifest, rules) == result
