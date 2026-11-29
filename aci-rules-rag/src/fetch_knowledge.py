"""Download the pinned primary-care textbook and verify its SHA-256."""
import argparse
from pathlib import Path
from urllib.request import urlopen, Request

from .common import ProtocolError, config, digest


def fetch(source):
    target = Path(source["path"])
    if target.exists():
        if digest(target.read_bytes()) != source["sha256"]:
            raise ProtocolError("Existing textbook differs from pinned SHA-256; not overwriting")
        return target
    with urlopen(Request(source["url"], headers={"User-Agent": "ACI-Rules-RAG research corpus preparation"}), timeout=120) as stream:
        data = stream.read()
    if not data.startswith(b"%PDF-") or digest(data) != source["sha256"]:
        raise ProtocolError("Downloaded textbook differs from pinned PDF; review source version")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation never overwrites a concurrently downloaded source.
    with target.open("xb") as stream:
        stream.write(data)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="configs/knowledge.yaml")
    args = parser.parse_args()
    print(fetch(config(args.source)))


if __name__ == "__main__":
    main()
