"""Sprawdzenie uzupełniania konfiguracji bez dostępu do sieci i modeli."""
import yaml

from src.common import write_json
from src.configure_run import initialize


def test_initialize_can_be_repeated_for_existing_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment = tmp_path / "experiment.yaml"
    generator = tmp_path / "generator.yaml"
    manifest = tmp_path / "data.json"
    experiment.write_text(yaml.safe_dump({"run_id": None, "output_directory": "outputs"}), encoding="utf-8")
    generator.write_text(yaml.safe_dump({"model_name": "generator", "model_revision": "a"*40}), encoding="utf-8")
    write_json(manifest, {"repository_commit": "c"*40})
    result = initialize(experiment, generator, manifest)
    assert result["run_id"].startswith("aci-")
    assert initialize(experiment, generator, manifest) == result
    write_json(tmp_path / "outputs/frozen_plan.json", {})
    assert initialize(experiment, generator, manifest) == result
