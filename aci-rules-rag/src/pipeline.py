"""Jedno polecenie: przygotowanie danych, generowanie notatek i analiza wyników."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from .common import ProtocolError, config, fingerprint, read_json, require_revision, write_json
from .prepare_data import OFFICIAL

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_dataset(root, revision):
    """Clone only when missing; never reset or switch an existing user's checkout."""
    require_revision(revision)
    repository = root / "data/raw/aci-bench"
    if not repository.exists():
        repository.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", OFFICIAL, str(repository)], check=True, cwd=root)
        subprocess.run(["git", "-C", str(repository), "checkout", "--detach", revision], check=True, cwd=root)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repository), *args], cwd=root, text=True).strip()
    if git("remote", "get-url", "origin").removesuffix(".git") != OFFICIAL.removesuffix(".git"):
        raise ProtocolError("Katalog danych nie pochodzi z oficjalnego ACI-Bench")
    if git("rev-parse", "HEAD") != revision:
        raise ProtocolError("Wersja ACI-Bench różni się od konfiguracji; istniejący checkout pozostał bez zmian")


class Pipeline:
    def __init__(self, root=ROOT, output=None, runner=None):
        self.root = Path(root).resolve()
        exp = config(self.root / "configs/experiment.yaml")
        self.output = Path(output or exp["output_directory"])
        if not self.output.is_absolute():
            self.output = self.root / self.output
        self.runner = runner or self._run
        self.completed_steps = []

    def _run(self, arguments):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        with self.current_log.open("wb") as log:
            result = subprocess.run([sys.executable, *map(str, arguments)], cwd=self.root,
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ProtocolError(f"Etap zakończył się błędem (kod {result.returncode}). Szczegóły: {self.current_log}")

    def _hashes(self, paths):
        return {str(path): file_hash(path) for path in paths}

    def stage(self, name, title, arguments, inputs=(), outputs=(), cache=True):
        inputs = [self.root / p for p in inputs]
        outputs = [self.root / p for p in outputs]
        # Changes to orchestration/storage code also invalidate cached stages.
        inputs += [self.root / "src/pipeline.py", self.root / "src/common.py"]
        signature = fingerprint({"command": list(map(str, arguments)), "inputs": self._hashes(inputs)})
        record_path = self.output / ".pipeline" / f"{name}.json"
        if cache and outputs and record_path.exists() and all(p.is_file() for p in outputs):
            record = read_json(record_path)
            if record.get("signature") == signature and record.get("outputs") == self._hashes(outputs):
                print(f"[gotowe] {title}", flush=True)
                return
        print(f"[praca] {title}", flush=True)
        # A failed rerun must never leave an old success marker usable.
        write_json(record_path, {"status": "running", "signature": signature})
        self.current_log = record_path.with_suffix(".log")
        try:
            self.runner(arguments)
            if not all(p.is_file() for p in outputs):
                raise ProtocolError(f"Etap {name} nie zapisał wymaganych wyników")
        except Exception:
            write_json(record_path, {"status": "failed", "signature": signature})
            raise
        write_json(record_path, {"status": "complete", "signature": signature, "outputs": self._hashes(outputs)})
        self.completed_steps.append(name)

    def prepare(self):
        print("Przygotowanie eksperymentu (bez generowania notatek).", flush=True)
        exp = config(self.root / "configs/experiment.yaml")
        ensure_dataset(self.root, exp["repository_commit"])
        self.stage("data", "Dane ACI-Bench", ["-m", "src.prepare_data"], cache=False)
        self.stage("configure", "Konfiguracja przebiegu", ["-m", "src.configure_run"], cache=False)
        self.stage("tokenizers", "Rewizje modeli i długości reguł",
                   ["scripts/verify_tokenizers.py", "--resolve-revisions"],
                   ["scripts/verify_tokenizers.py", "src/build_index.py", "rules/rules.jsonl",
                    "configs/generator.yaml", "configs/retrieval.yaml"], ["data/manifests/rule_token_validation.json"])
        # fetch_knowledge checks the actual PDF hash even when already downloaded.
        self.stage("textbook", "Podręcznik POZ", ["-m", "src.fetch_knowledge"], cache=False)
        rule_index, knowledge_index = self.output / "rule_index.json", self.output / "knowledge_index.json"
        self.stage("rule_index", "Indeks reguł", ["-m", "src.build_index", "--output", rule_index],
                   ["src/build_index.py", "rules/rules.jsonl", "configs/generator.yaml", "configs/retrieval.yaml"],
                   [rule_index])
        source = config(self.root / "configs/knowledge.yaml")
        self.stage("knowledge_index", "Indeks podręcznika", ["-m", "src.build_knowledge", "--output", knowledge_index],
                   ["src/build_knowledge.py", "src/retrieve_rules.py", "src/build_index.py",
                    "configs/knowledge.yaml", source["path"], "configs/generator.yaml", "configs/retrieval.yaml",
                    "requirements.corpus.txt"], [knowledge_index])
        for name, title, index in (("retrieval", "Dobór reguł B", rule_index),
                                   ("knowledge_retrieval", "Dobór wiedzy C", knowledge_index)):
            target = self.output / f"{name}.jsonl"
            windows = self.output / f"{name}_windows.jsonl"
            self.stage(name, title, ["-m", "src.retrieve_rules", "--split", exp["test_split"],
                                    "--index", index, "--output", target, "--windows-output", windows],
                       ["src/retrieve_rules.py", "src/build_index.py", index, "data/processed/consultations.jsonl"],
                       [target, str(target) + ".manifest.json", windows])
        self.stage("plan", "Plan zadań i budżety tokenów",
                   ["-m", "src.generate_notes", "plan", "--output", self.output,
                    "--retrieval", self.output / "retrieval.jsonl", "--knowledge-index", knowledge_index,
                    "--knowledge-retrieval", self.output / "knowledge_retrieval.jsonl"],
                   cache=False)
        plan = read_json(self.output / "plan.json")
        if plan["blocked"]:
            raise ProtocolError("Plan zablokowany przez wykluczenia budżetu")
        frozen = self.output / "frozen_plan.json"
        if frozen.exists():
            from .generate_notes import check_plan
            check_plan(read_json(frozen), plan)
        print(f"Plan: {len(plan['tasks'])} notatek, {len(plan['exclusions'])} wykluczeń.", flush=True)
        reuse_config = self.root / "configs/reuse.yaml"
        if reuse_config.exists():
            from .reuse_notes import import_notes
            count = import_notes(plan, self.root / config(reuse_config)["source"], self.output)
            print(f"Zachowano {count} historycznych notatek A/B; do wygenerowania pozostałe zadania C.", flush=True)

    def generate(self, benchmark=False):
        plan_path = self.output / "plan.json"
        plan = read_json(plan_path)
        inputs = [plan_path, "configs/generator.yaml", "configs/experiment.yaml",
                  "src/generate_notes.py", "src/model_loading.py", "src/build_index.py"]
        if benchmark:
            self.stage("benchmark", "Pomiar GPU", ["-m", "src.generate_notes", "benchmark", "--execute",
                                                    "--output", self.output], inputs, [self.output / "benchmark.json"])
        task_files = [self.output / "tasks" / f"{t['task_id']}.json" for t in plan["tasks"]]
        self.stage("generate", "Generowanie notatek A/B/C (wznowienie ukończonych zadań)",
                   ["-m", "src.generate_notes", "run", "--execute", "--output", self.output], inputs,
                   [self.output / "generations.jsonl", self.output / "frozen_plan.json", *task_files])

    def evaluate(self):
        generations = self.output / "generations.jsonl"
        frozen = self.output / "frozen_plan.json"
        if not generations.is_file() or not frozen.is_file():
            raise ProtocolError("Brak generacji lub planu przebiegu. Najpierw wykonaj: python -m src.pipeline run")
        metrics = self.output / "metrics.csv"
        self.stage("metrics", "Ocena sekcyjna ROUGE i R", ["-m", "src.compute_metrics", "--generations", generations,
                   "--output", metrics], [generations, "data/processed/references.jsonl", "src/compute_metrics.py",
                   "src/note_sections.py", "requirements.evaluation.txt"], [metrics])
        self.stage("analysis", "PB1–PB3, Holm i bootstrap", ["-m", "src.aggregate_results", "--metrics", metrics,
                   "--plan", frozen, "--output", self.output],
                   [metrics, frozen, "src/aggregate_results.py", "src/compute_metrics.py", "requirements.evaluation.txt"],
                   [self.output / name for name in ("consultation_means.csv", "macro_means.csv", "statistics.json", "missingness.json")])
        print(f"Wyniki: {self.output / 'statistics.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "prepare", "evaluate"],
                        help="run: pełny eksperyment; prepare: przygotowanie bez generacji; evaluate: sama ocena na CPU")
    parser.add_argument("--output", help="Katalog przebiegu; domyślnie z configs/experiment.yaml")
    parser.add_argument("--benchmark", action="store_true", help="Dodatkowy pomiar GPU przed generacją (tylko run)")
    args = parser.parse_args(argv)
    if args.benchmark and args.action != "run":
        parser.error("--benchmark jest dostępny tylko dla run")
    pipeline = Pipeline(output=args.output)
    try:
        if args.action in ("prepare", "run"):
            pipeline.prepare()
        if args.action == "run":
            pipeline.generate(benchmark=args.benchmark)
        if args.action in ("run", "evaluate"):
            pipeline.evaluate()
    except (ProtocolError, subprocess.CalledProcessError, OSError) as error:
        print(f"Pipeline zatrzymany: {error}\nPo usunięciu przyczyny powtórz to samo polecenie.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
