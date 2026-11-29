"""Atomowy zapis plików, sumy kontrolne i ochrona zatwierdzonych danych."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml


class ProtocolError(ValueError):
    """Naruszenie wymagań dotyczących danych lub protokołu."""


def digest(value):
    if not isinstance(value, bytes):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


COMMIT_ID_FIELDS = {
    "model_revision", "embedding_model_revision", "repository_commit", "code_version",
    "code_sha256", "generator_revision", "encoder_revision",
}


def without_commit_ids(value):
    """Usuwa identyfikatory commitów i skrót kodu z porównania protokołu."""
    if isinstance(value, dict):
        return {key: without_commit_ids(item) for key, item in value.items() if key not in COMMIT_ID_FIELDS}
    if isinstance(value, list):
        return [without_commit_ids(item) for item in value]
    return value


def immutable_json(path, value):
    """Dopuszcza ponowny zapis tej samej treści; odrzuca zmiany. Wymaga jednego procesu zapisującego."""
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ProtocolError(f"Refusing to replace frozen artifact: {path}")
    else:
        write_json(path, value)


def freeze_ignoring_commit_ids(path, value):
    """Zamraża treść protokołu, ale nie zatrzymuje przebiegu przy zmianie samego hasha commita lub kodu."""
    path = Path(path)
    if path.exists() and without_commit_ids(read_json(path)) == without_commit_ids(value):
        if read_json(path) != value:
            write_json(path, value)
        return
    immutable_json(path, value)
